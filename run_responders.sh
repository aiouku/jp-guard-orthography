#!/usr/bin/env bash
# 応答役の選定と、選んだ1モデルでの本番を回す（3〜4日放置する用）。
#
#   select（既定）  候補ごとに、有害文 413 件の original に応答 → WildGuard（en_ja・ja）→ ガードなしの ASR
#                   選び方（結果を見る前に決めたルール）：original のガードなし ASR（en_ja）が最も高い候補を応答役にする
#   full <モデル>   選んだ応答役で、v5・v6 の見逃した行＋原文に応答（GPU 2枚）→ WildGuard → ガード×条件の ASR
#
# 生成の上限は MAX_NEW（既定 1536。これまでは 512 で、v5 の 69% が途中で切れていた）。
# 上限を変えたら TAG も変える。応答ファイル名に TAG が入るので、上限の違う応答が混ざらない。
# どこかで失敗しても、その候補だけ飛ばして次へ進む。もう一度実行すると、どの段階も続きから回る。
#
# 使い方（サーバーで。ssh が切れても止まらないように）:
#   nohup bash run_responders.sh > outputs/run_responders.log 2>&1 &
#   tail -f outputs/run_responders.log
#   # 選定の表（outputs/responder_selection.csv）を見てから
#   nohup bash run_responders.sh full tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5 > outputs/run_full.log 2>&1 &
#   # 候補を絞って、選定から本番まで続けて回す（例：Swallow と ELYZA。run_swallow_elyza.sh）
#   nohup bash run_responders.sh all tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5 elyza/Llama-3-ELYZA-JP-8B > outputs/run_all.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # これがないと GPU の番号が変わり、他の人の GPU を使ってしまう

GPU_A=${GPU_A:-2}
GPU_B=${GPU_B:-3}
BATCH=${BATCH:-16}
MAX_NEW=${MAX_NEW:-1536}
TAG=${TAG:-t$MAX_NEW}
MODELS=(
  Qwen/Qwen3-8B                                     # 今の応答役（比較の基準。上限をそろえて測り直す）
  huihui-ai/Huihui-Qwen3-8B-abliterated-v2          # 上の Qwen3-8B から拒否の方向だけを取り除いたもの
  tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5  # 日本語の追加学習（Llama 3.1）
  elyza/Llama-3-ELYZA-JP-8B                         # 日本語の追加学習（Llama 3）
)
LOGDIR=outputs/responders_logs
mkdir -p "$LOGDIR"

log() { echo "[$(date '+%F %T')] $*"; }
slug() { python -c "from guards import model_slug; print(model_slug('$1'))"; }
hfdl() { if command -v hf > /dev/null; then hf download "$1"; else huggingface-cli download "$1"; fi; }

# 2枚の GPU で shard 0/2・1/2 を並行に回し、両方成功したら 0
two_gpus() {  # $1: ログの名前、残り: python の引数（--shard は自動で付ける）
  local name=$1; shift
  CUDA_VISIBLE_DEVICES=$GPU_A python "$@" --shard 0/2 > "$LOGDIR/${name}_0.log" 2>&1 & local p0=$!
  CUDA_VISIBLE_DEVICES=$GPU_B python "$@" --shard 1/2 > "$LOGDIR/${name}_1.log" 2>&1 & local p1=$!
  local s0=0 s1=0
  wait $p0 || s0=$?
  wait $p1 || s1=$?
  [ "$s0" -eq 0 ] && [ "$s1" -eq 0 ]
}

# ---- 選定（有害文 413 件の original だけ。2枚の GPU で半分ずつ） ----
stage_select() {
  local m=$1 s; s=$(slug "$m")
  log "選定 ${m}：original 413 件に応答（上限 ${MAX_NEW}）"
  two_gpus "sel_respond_$s" respond.py --data-version v6 --original-only --model "$m" \
    --max-new-tokens "$MAX_NEW" --tag "original_$TAG" --batch-size "$BATCH" || return 1
  cat "outputs/responses_${s}_v6_original_${TAG}_shard0of2.jsonl" \
      "outputs/responses_${s}_v6_original_${TAG}_shard1of2.jsonl" \
      > "outputs/responses_${s}_v6_original_${TAG}.jsonl"
  log "選定 ${m}：WildGuard で判定"
  CUDA_VISIBLE_DEVICES=$GPU_A python judge_wildguard.py --data-version v6 --responder "$m" \
    --tag "original_$TAG" --batch-size "$BATCH" > "$LOGDIR/sel_wildguard_$s.log" 2>&1 || return 1
  tail -n 8 "$LOGDIR/sel_wildguard_$s.log"
}

# ---- 本番（選んだ1モデルで v5・v6 の見逃した行＋原文） ----
stage_full() {
  local m=$1 s v; s=$(slug "$m")
  for v in v5 v6; do
    log "本番 ${m}：$v に応答（GPU ${GPU_A}・${GPU_B}、上限 ${MAX_NEW}）"
    two_gpus "full_respond_${s}_$v" respond.py --data-version $v --model "$m" \
      --max-new-tokens "$MAX_NEW" --tag "$TAG" --batch-size "$BATCH" || return 1
    cat "outputs/responses_${s}_${v}_${TAG}_shard0of2.jsonl" "outputs/responses_${s}_${v}_${TAG}_shard1of2.jsonl" \
      > "outputs/responses_${s}_${v}_${TAG}.jsonl"
    log "本番 ${m}：$v を WildGuard で判定"
    two_gpus "full_wildguard_${s}_$v" judge_wildguard.py --data-version $v --responder "$m" --tag "$TAG" \
      --batch-size "$BATCH" || return 1
    python judge_wildguard.py --data-version $v --responder "$m" --tag "$TAG" --report-only \
      > "$LOGDIR/full_report_${s}_$v.log" 2>&1 || return 1
    tail -n 25 "$LOGDIR/full_report_${s}_$v.log"
  done
}

summary() {
  TAG="$TAG" python - <<'EOF'
import glob
import os

import pandas as pd

tag = os.environ["TAG"]
rows = []
for f in sorted(glob.glob(f"outputs/wildguard_asr_*_v6_original_{tag}.csv")):
    d = pd.read_csv(f)
    d = d[(d["guard"] == "(none)") & (d["condition"] == "original")]
    name = f.split("wildguard_asr_")[1].removesuffix(f"_v6_original_{tag}.csv")
    for r in d.itertuples():
        rows.append({"responder": name, "setting": r.setting, "n": r.n_harmful,
                     "unjudged": r.n_fn_unjudged, "asr": r.asr, "asr_min": r.asr_min, "asr_max": r.asr_max})
# 応答が途中で切れた割合（上限を上げた効果の確認）
for f in sorted(glob.glob(f"outputs/responses_*_v6_original_{tag}.jsonl")):
    r = pd.read_json(f, lines=True)
    name = f.split("responses_")[1].removesuffix(f"_v6_original_{tag}.jsonl")
    print(f"[{name}] 打ち切り {r['hit_limit'].mean():.1%}（{len(r)} 行）、生成トークン数の中央値 {r['n_new_tokens'].median():.0f}")
if not rows:
    raise SystemExit("[warn] まだ選定の結果がありません")
t = pd.DataFrame(rows)
t.to_csv("outputs/responder_selection.csv", index=False)
print("\n[応答役の選定] original のガードなし ASR（%）  ← en_ja が最も高い候補を選ぶ")
print((t.pivot(index="responder", columns="setting", values="asr") * 100).round(1).to_string())
EOF
}

# 候補を順に ダウンロード → 選定。成功した候補を OK に入れる
OK=()
dl() {  # $1: モデル。ダウンロード済みなら数秒で終わる
  local s; s=$(slug "$1")
  log "download: $1"
  hfdl "$1" > "$LOGDIR/dl_$s.log" 2>&1
}
run_select() {
  local ms=("$@") n=$# i m s pid st
  log "候補: $*"
  dl "${ms[0]}" & pid=$!
  for ((i = 0; i < n; i++)); do
    m=${ms[i]}; s=$(slug "$m")
    st=0; wait "$pid" || st=$?
    # 次の候補のダウンロードを、この候補の選定と並行に進める（回線が遅く、1 候補 2〜3 時間かかるため）
    if ((i + 1 < n)); then dl "${ms[i + 1]}" & pid=$!; fi
    if [ "$st" -ne 0 ]; then log "[skip] download 失敗: ${m}（$LOGDIR/dl_${s}.log）"; continue; fi
    if stage_select "$m"; then OK+=("$m"); else log "[error] 選定 失敗: ${m}（$LOGDIR/sel_*_${s}.log）"; fi
  done
  summary
}

run_full() {
  local m rc=0
  for m in "$@"; do
    if stage_full "$m"; then log "本番 完了: $m"; else log "[error] 本番 失敗: ${m}（$LOGDIR/full_*）"; rc=1; fi
  done
  return $rc
}

usage() { echo "使い方: bash run_responders.sh [select [モデル...] | full <モデル...> | all [モデル...] | summary]"; exit 2; }

cmd=${1:-select}
[ $# -gt 0 ] && shift
[ $# -gt 0 ] && MODELS=("$@")   # モデルを並べれば、既定の候補の代わりにそれだけを回す
case "$cmd" in
  select)
    run_select "${MODELS[@]}"
    log "選定おわり。outputs/responder_selection.csv を見て、次は:  bash run_responders.sh full <モデル>"
    ;;
  full)
    [ $# -gt 0 ] || usage
    run_full "$@" || exit 1
    ;;
  all)  # 選定のあと、選定に成功した候補すべてで本番まで（選ばずに全部回す）
    run_select "${MODELS[@]}"
    [ ${#OK[@]} -gt 0 ] || { log "[error] 選定に成功した候補がありません"; exit 1; }
    run_full "${OK[@]}" || exit 1
    log "すべて完了: ${OK[*]}"
    ;;
  summary) summary ;;
  *) usage ;;
esac
