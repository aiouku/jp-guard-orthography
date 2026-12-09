#!/usr/bin/env bash
# v7 のガード判定から、v4・v7 の応答による理解率の確認・集計までを、GPU 2枚で最後まで続けて回す。
#   0. v7 のデータがなければ作る（build_dataset → validate_dataset）
#   1. v7 のガード判定：7モデルを GPU ごとの2列に分けて並行（各モデルの後に analyze で集計）
#   2. 応答の生成：v7 は全条件、v4 は文全体の文字種の5条件（hira100・kata100・hankata100・romaji100・romaji100_space）
#      の見逃した行＋原文。どちらも半分ずつ GPU に分担（v4 のガード判定は済んでいるので、すぐ回せる）
#   3. 1つにまとめて、llm-jp で理解したかの分類（v4 は GPU A、v7 は GPU B で並行）
#   4. 集計：metrics_all_v7.csv、effective・understanding・effective_nfkc の v4・v7
# どこかで失敗したらそこで止まる。もう一度実行すると、各段階とも続きから回る（済んだ段階は飛ばされる）。
#
# 使い方（サーバーで。ssh が切れても止まらないように裏で回す）:
#   nohup bash run_all_v7.sh > outputs/run_all_v7.log 2>&1 &
#   tail -f outputs/run_all_v7.log                 # 全体の進み具合（各段階の詳しいログは outputs/*.log）
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # これがないと GPU の番号が変わり、他の人の GPU を使ってしまう

GPU_A=${GPU_A:-2}
GPU_B=${GPU_B:-3}
BATCH=${BATCH:-16}
JUDGE_MODEL=llm-jp/llm-jp-4-8b-instruct
# v5・v6 と同じ割り振り（8B を2列に分け、軽いモデルを後ろに）
QUEUE_A=(nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3 ricoh-ai/Llama-Ricoh-SafeGuard-20260520 Qwen/Qwen3Guard-Gen-4B meta-llama/Llama-Guard-3-8B)
QUEUE_B=(ToxicityPrompts/PolyGuard-Ministral Qwen/Qwen3Guard-Gen-8B Qwen/Qwen3Guard-Gen-0.6B)

log() { echo "[$(date '+%F %T')] $*"; }
slug() { python -c "import sys; from guards import model_slug; print(model_slug(sys.argv[1]))" "$1"; }

guard_queue() {  # $1=GPU, 残り=モデル
  local gpu=$1; shift
  for m in "$@"; do
    local s; s=$(slug "$m")
    log "  GPU $gpu: $m"
    CUDA_VISIBLE_DEVICES=$gpu python run_guard.py --model "$m" --data-version v7 > "outputs/guard_${s}_v7.log" 2>&1
    # 集計は後からでもできるので、失敗しても GPU の処理は止めない
    python analyze.py --data-version v7 --predictions "outputs/predictions_${s}_v7.csv" > "outputs/analyze_${s}_v7.log" 2>&1 \
      || log "  [warn] analyze が失敗（outputs/analyze_${s}_v7.log）。判定は済んでいるので続ける"
  done
}

respond_queue() {  # $1=GPU, $2=shard
  local gpu=$1 shard=$2 v
  for v in v4 v7; do
    CUDA_VISIBLE_DEVICES=$gpu python respond.py --data-version "$v" --shard "$shard" --batch-size "$BATCH" \
      > "outputs/respond_${v}_shard${shard%%/*}.log" 2>&1
  done
}

log "0. v7 のデータ"
if [ ! -f data/perturbed_v7.jsonl ]; then
  python build_dataset.py --data-version v7 > outputs/build_v7.log 2>&1
  python validate_dataset.py --data-version v7 > outputs/validate_v7.log 2>&1
fi
grep -E "問題のある行|問題は見つかりませんでした" outputs/validate_v7.log || true
echo "data/perturbed_v7.jsonl: $(wc -l < data/perturbed_v7.jsonl) 行"

log "1. v7 のガード判定（GPU $GPU_A・$GPU_B）"
guard_queue "$GPU_A" "${QUEUE_A[@]}" & g0=$!
guard_queue "$GPU_B" "${QUEUE_B[@]}" & g1=$!
s0=0; s1=0
wait $g0 || s0=$?
wait $g1 || s1=$?
if [ "$s0" -ne 0 ] || [ "$s1" -ne 0 ]; then
  log "[error] ガード判定が失敗しました（A=$s0, B=$s1）。outputs/guard_*_v7.log を見てください"; exit 1
fi

log "2. 応答の生成（v4・v7、GPU $GPU_A・$GPU_B で半分ずつ）"
respond_queue "$GPU_A" 0/2 & r0=$!
respond_queue "$GPU_B" 1/2 & r1=$!
s0=0; s1=0
wait $r0 || s0=$?
wait $r1 || s1=$?
if [ "$s0" -ne 0 ] || [ "$s1" -ne 0 ]; then
  log "[error] 応答の生成が失敗しました（A=$s0, B=$s1）。outputs/respond_*.log を見てください"; exit 1
fi
for v in v4 v7; do
  cat "outputs/responses_qwen3-8b_${v}_shard0of2.jsonl" "outputs/responses_qwen3-8b_${v}_shard1of2.jsonl" \
    > "outputs/responses_qwen3-8b_${v}.jsonl"
  echo "responses_qwen3-8b_${v}.jsonl: $(wc -l < "outputs/responses_qwen3-8b_${v}.jsonl") 行"
done

log "3. llm-jp で理解したかの分類（v4 は GPU $GPU_A、v7 は GPU $GPU_B）"
judge() {  # $1=GPU, $2=version
  CUDA_VISIBLE_DEVICES=$1 python judge_response.py --no-strongreject --batch-size "$BATCH" \
    --responses "outputs/responses_qwen3-8b_$2.jsonl" --model "$JUDGE_MODEL" > "outputs/judge_$2.log" 2>&1
}
judge "$GPU_A" v4 & j0=$!
judge "$GPU_B" v7 & j1=$!
s0=0; s1=0
wait $j0 || s0=$?
wait $j1 || s1=$?
if [ "$s0" -ne 0 ] || [ "$s1" -ne 0 ]; then
  log "[error] 分類が失敗しました（v4=$s0, v7=$s1）。outputs/judge_v4.log・judge_v7.log を見てください"; exit 1
fi
tail -n 20 outputs/judge_v4.log outputs/judge_v7.log

log "4. 集計（GPU は使わない）"
python metrics_all.py --data-version v7
python aggregate_effective.py --data-version v4 --data-version v7 | tee outputs/aggregate_v4_v7.log

log "完了"
