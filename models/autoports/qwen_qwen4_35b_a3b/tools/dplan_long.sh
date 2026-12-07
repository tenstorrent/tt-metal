#!/bin/bash
# moe_dev_plan at long and agentic prompts (served, release config via the caller's env): cold TTFT at 4K / 32K (x3),
# then a cached 32K prefix + a fresh 1K suffix x12 (per-rep TTFT must not grow). Args: tag. Under devjob.
set -u
TAG=${1:-dlong}
HERE=$(cd "$(dirname "$0")" && pwd)
export OUT=/home/ubuntu/bringup/serve_logs/dplan_long_${TAG}_$(date -u +%Y%m%dT%H%M%S); mkdir -p $OUT
export MAXSEQS_REAL=${MAXSEQS_REAL:-8} MAX_BATCHED=8192 EXTRA_SERVER_ARGS="--max-num-batched-tokens 8192"
export QWEN4_PREFILL_PROFILE=${QWEN4_PREFILL_PROFILE:-0}
export EVAL_CMD="python $HERE/prefill_budget.py --url http://127.0.0.1:8000 --model Qwen/Qwen4-35B-A3B --tag $TAG \
  --steps $OUT/steps.jsonl --out $OUT/prefill_budget.jsonl --lens 4096,32768 --reps 3,3 --no-stall --suffix-reps 12"
bash $HERE/serve_run.sh --profile qwen4
