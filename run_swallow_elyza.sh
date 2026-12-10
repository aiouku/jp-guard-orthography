#!/usr/bin/env bash
# Swallow と ELYZA の2つを応答役として、ダウンロード → 選定（original 413件）→ 本番（v5・v6）まで一括で回す。
# 生成の上限は 1536 トークン（run_responders.sh の MAX_NEW）。
#
# 使い方（サーバーで。これだけ打てば裏で動き始め、ssh が切れても止まらない）:
#   bash run_swallow_elyza.sh
#   tail -f outputs/run_swallow_elyza.log      # 様子を見る（Ctrl+C で表示だけやめる）
# 途中で止まっても、もう一度 bash run_swallow_elyza.sh で続きから回る。
# GPU 2・3 にほかの処理が載っていると始めない（FORCE=1 を付けると構わず始める）。
set -uo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
MODELS=(
  tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5
  elyza/Llama-3-ELYZA-JP-8B
)
LOG=outputs/run_swallow_elyza.log
GPUS="${GPU_A:-2},${GPU_B:-3}"

if [ -n "${RUN_BG:-}" ]; then   # 裏で動いている本体
  exec bash run_responders.sh all "${MODELS[@]}"
fi

# ---- 始める前の確認 ----
ng() { echo "[中止] $*"; exit 1; }
if ! python -c "import torch, transformers" > /dev/null 2>&1; then
  # guard 環境が有効でなければ有効にする
  if command -v micromamba > /dev/null; then
    eval "$(micromamba shell hook -s bash)" && micromamba activate guard
  fi
  python -c "import torch, transformers" > /dev/null 2>&1 || ng "python に torch・transformers がありません（micromamba activate guard してから）"
fi
command -v hf > /dev/null || command -v huggingface-cli > /dev/null || ng "hf（huggingface-cli）がありません"
if pgrep -u "$(id -u)" -f "run_responders.sh" > /dev/null; then
  ng "run_responders.sh がもう動いています（pgrep -u $(id -un) -af run_responders.sh で確認）"
fi
n=$(ls outputs/predictions_*_v5.csv outputs/predictions_*_v6.csv 2> /dev/null | wc -l | tr -d " ")
[ "$n" -eq 14 ] || ng "ガードの判定結果 outputs/predictions_*_v5・v6.csv が ${n} 個（14 個のはず）"
free_gb=$(df -Pk "${HF_HOME:-$HOME}" | awk 'NR == 2 {print int($4 / 1024 / 1024)}')
[ "$free_gb" -ge 40 ] || ng "モデルを置く場所（${HF_HOME:-$HOME}）の空きが ${free_gb}GB（2 モデルで約 32GB 要る）"
if command -v nvidia-smi > /dev/null; then
  busy=$(nvidia-smi -i "$GPUS" --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 > 1000 {print "GPU " $1 "（" $2 " MiB 使用中）"}')
  if [ -n "$busy" ] && [ -z "${FORCE:-}" ]; then
    ng "ほかの処理が載っています: ${busy}。待つか、構わず始めるなら FORCE=1 bash run_swallow_elyza.sh"
  fi
fi
echo "[確認 OK] 環境・判定結果 ${n} 個・空き ${free_gb}GB・GPU ${GPUS}"

# ---- 裏で始める ----
mkdir -p outputs
RUN_BG=1 nohup bash "$0" >> "$LOG" 2>&1 < /dev/null &
echo "[開始] pid $!  ダウンロード → 選定 → 本番（全体で 1.5〜3 日の見込み）"
echo "  様子を見る:  tail -f $LOG"
echo "  止める:      pkill -u $(id -un) -f run_responders.sh; pkill -u $(id -un) -f 'respond.py|judge_wildguard.py'"
