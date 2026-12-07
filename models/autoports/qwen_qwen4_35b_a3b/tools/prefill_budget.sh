#!/bin/bash
# Served TTFT (one user, 4K / 32K / 128K) and the decode stall of 4 users during a 32K prefill at one chunked-prefill
# budget. Under devjob from the repo root:
#   SNAPSHOT=1 HANG_S=900 bash models/autoports/qwen_qwen4_35b_a3b/tools/devjob.sh pfb_8192 1800 \
#     bash models/autoports/qwen_qwen4_35b_a3b/tools/prefill_budget.sh 8192 [check]
# check: also SERVED_CHECK=1 (served_check.py at max_num_seqs 16). max_num_seqs 16, max_model_len 172032 (release).
set -u
N=${1:?budget}; CHK=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
export OUT=/home/ubuntu/bringup/serve_logs/pfb_${N}_$(date -u +%Y%m%dT%H%M%S); mkdir -p $OUT
export MAXSEQS_REAL=16 MAX_BATCHED=$N EXTRA_SERVER_ARGS="--max-num-batched-tokens $N"
[ "$CHK" = check ] && export SERVED_CHECK=1
export EVAL_CMD="python $HERE/prefill_budget.py --url http://127.0.0.1:8000 --model Qwen/Qwen4-35B-A3B --tag b$N \
  --steps $OUT/steps.jsonl --out $OUT/prefill_budget.jsonl --reps ${PFB_REPS:-5,3,2,2}"
bash $HERE/serve_run.sh --profile qwen4
