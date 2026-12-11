#!/bin/bash
# Workstream B C1: release served config (8 seats, max_model_len 524288, prefix caching, buckets auto, pool from the
# adapter = 563200 at release, chunked prefill 8192, KV_LATE + PRESCALE) + tools/wsb_c1_bench.py (MATRIX, MAXTOK),
# then served_check-free stop. Step log in the serve OUT dir. Run from the repo root under devjob (SNAPSHOT=1):
#   bash .../tools/devjob.sh wsb_c1 5400 bash models/autoports/qwen_qwen4_35b_a3b/tools/wsb_c1.sh <out_dir>
set -u
RES=${1:-/tmp/wsb_c1}; mkdir -p "$RES"
cd "$(dirname "$0")/../../../.." || exit 1
MD=$(pwd)/models/autoports/qwen_qwen4_35b_a3b
export MAXLEN_REAL=${MAXLEN_REAL:-524288} MAXSEQS_REAL=${MAXSEQS_REAL:-8} HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-1800}
export QSA_PF_KV_LATE=${QSA_PF_KV_LATE:-1} QSA_PF_SDPA_PRESCALE=${QSA_PF_SDPA_PRESCALE:-1}
export EXTRA_SERVER_ARGS="--max-num-batched-tokens 8192${MAX_QUEUED_REQS:+ --max-num-queued-reqs $MAX_QUEUED_REQS}"  # R10: no default chat-template kwargs (= template defaults; they made enable_thinking=false a 400). MAX_QUEUED_REQS (deploy, e.g. 16): running+waiting cap, overflow -> HTTP 503 (served_check speed uses 32 concurrent: leave unset there)
export OUT=$RES/serve
# CLIENT=c1 (default): the C1 matrix; CLIENT=soak: tools/wsb_soak.py (SOAK_ARGS, e.g. "--sessions 4 --minutes 30")
if [ "${CLIENT:-c1}" = soak ]; then
  export EVAL_CMD="python $MD/tools/wsb_soak.py ${SOAK_ARGS:-} --out $RES/soak.jsonl"
  # a hang throws instead of waiting forever: Metal's operation timeout (the engine dies; serve_run then stops)
  export TT_METAL_OPERATION_TIMEOUT_SECONDS=${OP_TIMEOUT_S:-120}
else
  export EVAL_CMD="python $MD/tools/wsb_c1_bench.py --matrix ${MATRIX:-default} --max-tokens ${MAXTOK:-2048} --out $RES/c1.jsonl"
fi
echo "[wsb_c1] client ${CLIENT:-c1}; candidate env: $(env | grep -E '^(QMK_|QWEN4_|QSA_)' | tr '\n' ' ')"
bash $MD/tools/serve_run.sh --profile qwen4
rc=$?
python3 $MD/tools/wsb_steplog_stats.py $OUT/steps.jsonl > $RES/steplog_stats.txt 2>&1
grep -q -E 'FAILED|TT_THROW|timeout' $RES/serve/eval.log 2>/dev/null && echo DEVJOB_UNCLEAN
exit $rc
