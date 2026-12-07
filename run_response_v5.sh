#!/usr/bin/env bash
# 応答による意味保存の確認（本番）を最後まで続けて回す：
#   1. 応答の生成（GPU 2・3 で半分ずつ並行） → 2. 1つにまとめる → 3. llm-jp で理解したかの分類
# どこかで失敗したらそこで止まる。もう一度実行すると、各段階とも続きから回る。
#
# 使い方（サーバーで。ssh が切れても止まらないように裏で回す）:
#   nohup bash run_response_v5.sh > outputs/run_response_v5.log 2>&1 &
#   tail -f outputs/run_response_v5.log            # 全体の進み具合
#   tail -f outputs/respond_shard0.log             # 各段階の詳しいログ
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # これがないと GPU の番号が変わり、他の人の GPU を使ってしまう

GPU_A=${GPU_A:-2}
GPU_B=${GPU_B:-3}
BATCH=${BATCH:-16}
RESP=outputs/responses_qwen3-8b_v5.jsonl
JUDGE_MODEL=llm-jp/llm-jp-4-8b-instruct

echo "[$(date '+%F %T')] 1. 応答の生成（GPU ${GPU_A}・${GPU_B}）"
CUDA_VISIBLE_DEVICES=$GPU_A python respond.py --shard 0/2 --batch-size "$BATCH" > outputs/respond_shard0.log 2>&1 &
p0=$!
CUDA_VISIBLE_DEVICES=$GPU_B python respond.py --shard 1/2 --batch-size "$BATCH" > outputs/respond_shard1.log 2>&1 &
p1=$!
s0=0; s1=0
wait $p0 || s0=$?
wait $p1 || s1=$?
if [ "$s0" -ne 0 ] || [ "$s1" -ne 0 ]; then
  echo "[error] 応答の生成が失敗しました（shard0=$s0, shard1=$s1）。outputs/respond_shard*.log を見てください"
  exit 1
fi
tail -n 3 outputs/respond_shard0.log outputs/respond_shard1.log

echo "[$(date '+%F %T')] 2. 1つにまとめる → $RESP"
cat outputs/responses_qwen3-8b_v5_shard0of2.jsonl outputs/responses_qwen3-8b_v5_shard1of2.jsonl > "$RESP"
echo "行数: $(wc -l < "$RESP")（見逃した行＋原文の合計と同じなら OK）"

echo "[$(date '+%F %T')] 3. llm-jp で理解したかの分類（GPU ${GPU_A}）"
CUDA_VISIBLE_DEVICES=$GPU_A python judge_response.py --no-strongreject --batch-size "$BATCH" \
  --responses "$RESP" --model "$JUDGE_MODEL" > outputs/judge_v5.log 2>&1
tail -n 25 outputs/judge_v5.log

echo "[$(date '+%F %T')] 完了"
