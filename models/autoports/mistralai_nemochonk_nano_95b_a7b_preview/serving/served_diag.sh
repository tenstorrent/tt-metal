#!/bin/bash
# One device job: name the compiles and trace re-captures left after the served warm-up (follow-up of served_warm).
# Same server flags as serving/served_warm.sh (PREFILL_BUCKETS, P0_BUCKETS, SNAP_RTCOPY, kring; buckets 1,16; MAX_MODEL_LEN
# as served; MAX_NUM_SEQS 16), the shared JIT cache, plus NEMOCHONK_STEP_LOG_OPS=1 and TT_METAL_TRACE_ALLOC_TRACEBACKS=1
# (tt/step_log.py: one record per op that compiles, with its model frames; the allocating op and Python stack of every
# live post-capture buffer behind a re-capture). Phases: B=1 128/128, B=16 128/128 x2, mixed (12 requests, 4
# continuations), the 22 API tests. Timing in this job is not representative (per-op counter reads, tracebacks).
#   LANE=all bash tools/snapjob.sh served_diag 4800 1800 -- bash serving/served_diag.sh
set -u
set -o pipefail
ROOT=/home/ttuser/bringup-nemochonk-claude
M=${SNAP:-$ROOT/tt-metal}/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
OUT=$ROOT/runs/nemochonk-claude/served_diag_$(date -u +%H%M)
mkdir -p $OUT
export MAX_NUM_SEQS=${MAX_NUM_SEQS:-16} NEMOCHONK_STATS_PATH=$OUT/stats.json
export NEMOCHONK_PREFILL_BUCKETS=1 NEMOCHONK_PREFILL_P0_BUCKETS=1 NEMOCHONK_SNAP_RTCOPY=1 NEMO_MQA_EXP=kring
export NEMOCHONK_STEP_LOG=$OUT/steps.jsonl NEMOCHONK_STEP_LOG_OPS=1 TT_METAL_TRACE_ALLOC_TRACEBACKS=1
source $ROOT/tt-metal/python_env/bin/activate
MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview
mark() { python3 -c "import time;print('$1', time.perf_counter())" >> $OUT/phases.txt; }
PORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])")
export PORT
bash $M/serving/serve.sh > $OUT/server.log 2>&1 &
SPID=$!
trap 'kill -INT $SPID 2>/dev/null; sleep 20; kill -KILL $SPID 2>/dev/null' EXIT
t0=$(date +%s)
for i in $(seq 1 360); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -q NemoChonk && break
  kill -0 $SPID 2>/dev/null || { echo "[served_diag] server died"; grep -E "TT_THROW|Error|error" $OUT/server.log | head -20; exit 1; }
  sleep 10
done
echo "[served_diag] server ready after $(( $(date +%s) - t0 )) s"
rc=0
B() { python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model $MODEL --rows-out $OUT/rows.jsonl "$@"; }
mark b1;    B sweep --batch 1 --prompt 128 --out 128 --warmup 0 --repeats 2 2>&1 | tail -2 || rc=1
mark b16;   B sweep --batch 16 --prompt 128 --out 128 --warmup 0 --repeats 2 2>&1 | tail -2 || rc=1
mark mixed; python $M/tools/served_mixed.py --url http://127.0.0.1:$PORT --model $MODEL --n 12 --continuations 4 \
              --rows-out $OUT/mixed.jsonl 2>&1 | tail -3 || rc=1
mark api;   bash $M/tools/api_tests.sh $PORT $MODEL $OUT/api 2>&1 | tail -2
mark end
for k in 1 2; do curl -s -m 60 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"flush\",\"max_tokens\":2}" > /dev/null; sleep 1; done
kill -INT $SPID 2>/dev/null; wait $SPID 2>/dev/null
trap - EXIT
python3 $M/tools/served_warmcheck.py $OUT/steps.jsonl $OUT/phases.txt 2>&1 | grep -E "^WARMUP|^COMPILE|^UNSAFE|^SUMMARY" \
  | cut -c1-600 || rc=1
echo "[served_diag] out $OUT rc=$rc"
exit $rc
