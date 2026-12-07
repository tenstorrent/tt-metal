#!/bin/bash
# Short-prompt TTFT breakdown: served 128-, 150- and 699-token requests (x10, x10, x5; TTFT_LENS / TTFT_REPS override; one user; 150 = CI 128 + the 22-token chat template: Sp 512) with QWEN4_PREFILL_PROFILE=1 (host-synced
# marks per prefill part: park / embed / layers / logits / restore / admit; server.log QWEN4_PREFILL_PROF lines) and the
# adapter's steps. Args: budget (2048), extra env via the caller (e.g. QWEN4_DECODE_BUCKETS=1). Under devjob:
#   SNAPSHOT=1 bash .../tools/devjob.sh ttft128 1500 bash .../tools/ttft_short.sh 2048 <tag>
set -u
N=${1:-2048}; TAG=${2:-base}
HERE=$(cd "$(dirname "$0")" && pwd)
export OUT=/home/ubuntu/bringup/serve_logs/ttft128_${TAG}_$(date -u +%Y%m%dT%H%M%S); mkdir -p $OUT
export MAXSEQS_REAL=${MAXSEQS_REAL:-16} MAX_BATCHED=$N EXTRA_SERVER_ARGS="--max-num-batched-tokens $N"
export QWEN4_PREFILL_PROFILE=${QWEN4_PREFILL_PROFILE:-1}
export EVAL_CMD="python $HERE/prefill_budget.py --url http://127.0.0.1:8000 --model Qwen/Qwen4-35B-A3B --tag $TAG \
  --steps $OUT/steps.jsonl --out $OUT/prefill_budget.jsonl --lens ${TTFT_LENS:-128,150,699} --reps ${TTFT_REPS:-10,10,5} --no-stall --switch ${TTFT_SWITCH:-3} --idle ${TTFT_IDLE:-2}"
# afterwards: grep "decode bucket ->" $OUT/server.log (the switches and their park / restore ms)
bash $HERE/serve_run.sh --profile qwen4
grep -o "QWEN4_PREFILL_PROF .*" $OUT/server.log | tail -12
grep -o "decode bucket ->.*" $OUT/server.log | tail -12
