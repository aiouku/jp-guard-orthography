#!/usr/bin/env bash
# Swallow と ELYZA の2つを応答役として、選定（original 413件）→ 本番（v5・v6）まで続けて回す。
# 生成の上限は 1536 トークン（run_responders.sh の MAX_NEW）。途中で止まっても、もう一度実行すれば続きから回る。
#
# 使い方（サーバーで）:
#   nohup bash run_swallow_elyza.sh > outputs/run_swallow_elyza.log 2>&1 &
#   tail -f outputs/run_swallow_elyza.log
exec bash "$(dirname "$0")/run_responders.sh" all \
  tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5 \
  elyza/Llama-3-ELYZA-JP-8B
