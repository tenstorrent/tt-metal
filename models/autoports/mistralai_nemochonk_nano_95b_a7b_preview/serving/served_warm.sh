#!/bin/bash
# One device job: served warm-up with the prefill-shape flags (lead's served_warm). Server flags:
#   NEMOCHONK_PREFILL_BUCKETS=1 NEMOCHONK_PREFILL_P0_BUCKETS=1 NEMOCHONK_SNAP_RTCOPY=1 NEMO_MQA_EXP=kring,
#   decode buckets default (1,16), MAX_MODEL_LEN as served (serve.sh default), MAX_NUM_SEQS=16.
# Run 1, cold JIT cache (a fresh TT_METAL_CACHE of this job): warm-up wall time, then bench B=1 128/128 and B=16
#   128/128, a mixed-length pass (tools/served_mixed.py: staggered arrivals, prompts 100-6000, continuations), and the
#   22 API tests. tools/served_warmcheck.py counts new programs and trace re-captures after warm-up (target 0 each)
#   and names the prefill rows (start, end) behind any.
# Run 2, warm JIT cache (same TT_METAL_CACHE): warm-up wall time, B=16 128/128 again.
# Runs 3 and 4, prefill-admission knobs at B=16 128/128 (warm cache): decode interleave off; max_num_batched_tokens 2048.
#   LANE=all bash tools/snapjob.sh served_warm 9000 2400 -- bash serving/served_warm.sh
set -u
set -o pipefail
ROOT=/home/ttuser/bringup-nemochonk-claude
M=${SNAP:-$ROOT/tt-metal}/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
OUT=$ROOT/runs/nemochonk-claude/served_warm_$(date -u +%H%M)
mkdir -p $OUT
export MAX_NUM_SEQS=${MAX_NUM_SEQS:-16} NEMOCHONK_STATS_PATH=$OUT/stats.json
export NEMOCHONK_PREFILL_BUCKETS=1 NEMOCHONK_PREFILL_P0_BUCKETS=1 NEMOCHONK_SNAP_RTCOPY=1 NEMO_MQA_EXP=kring
export TT_METAL_CACHE=$OUT/jit
mkdir -p $TT_METAL_CACHE
source $ROOT/tt-metal/python_env/bin/activate
MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview
mark() { python3 -c "import time;print('$1', time.perf_counter())" >> $OUT/phases.txt; }
SPID=
stop_server() {
  [ -n "$SPID" ] || return 0
  # the step log flushes at a call >= 0.5 s after its last flush: two small requests 1 s apart
  for k in 1 2; do curl -s -m 60 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"flush\",\"max_tokens\":2}" > /dev/null; sleep 1; done
  kill -INT $SPID 2>/dev/null; wait $SPID 2>/dev/null; SPID=
}
trap 'kill -INT $SPID 2>/dev/null; sleep 20; kill -KILL $SPID 2>/dev/null' EXIT
start_server() {  # $1 label; the caller sets NEMOCHONK_STEP_LOG and any knob env
  PORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])")
  export PORT
  local t0=$(date +%s)
  bash $M/serving/serve.sh > $OUT/server_$1.log 2>&1 &
  SPID=$!
  for i in $(seq 1 720); do
    curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -q NemoChonk && break
    kill -0 $SPID 2>/dev/null || { echo "[served_warm] $1: server died"; grep -E "TT_THROW|Error|error" $OUT/server_$1.log | head -20; return 1; }
    [ $((i % 6)) = 0 ] && echo "[served_warm] $1: waiting $((i*10)) s: $(grep -E '^\[nemochonk\]|^\[decode\]' $OUT/server_$1.log | tail -1 | cut -c1-150)"
    sleep 10
  done
  echo "[served_warm] $1: server ready after $(( $(date +%s) - t0 )) s (start to /v1/models)"
  grep -E "warmup prefill:|p0_shapes|warm prefill bucket 8192" $OUT/server_$1.log | cut -c1-400 | tail -4
}
B() { python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model $MODEL --rows-out $OUT/rows.jsonl "$@"; }
rc=0

# ---- run 1: cold JIT cache, full measurement
export NEMOCHONK_STEP_LOG=$OUT/steps_cold.jsonl
start_server cold || exit 1
mark b1;    B --json-out $OUT/b1.json sweep --batch 1 --prompt 128 --out 128 --warmup 1 --repeats 3 2>&1 | tail -3 || rc=1
mark b16;   B --json-out $OUT/b16.json sweep --batch 16 --prompt 128 --out 128 --warmup 1 --repeats 3 2>&1 | tail -3 || rc=1
mark mixed; python $M/tools/served_mixed.py --url http://127.0.0.1:$PORT --model $MODEL --n 24 --continuations 6 \
              --rows-out $OUT/mixed.jsonl 2>&1 | tail -26 || rc=1
mark api;   bash $M/tools/api_tests.sh $PORT $MODEL $OUT/api 2>&1 | tail -6 || rc=1
mark end
cat $NEMOCHONK_STATS_PATH; echo
stop_server
python3 $M/tools/served_warmcheck.py $OUT/steps_cold.jsonl $OUT/phases.txt 2>&1 | tail -40 || rc=1
python3 $M/tools/served_timeline.py $OUT/steps_cold.jsonl $OUT/rows.jsonl --batch 16 --prompt 128 2>&1 | head -30 || rc=1
python3 $M/tools/served_timeline.py $OUT/steps_cold.jsonl $OUT/rows.jsonl --batch 1 --prompt 128 2>&1 | head -12 || rc=1

# ---- run 2: warm JIT cache
export NEMOCHONK_STEP_LOG=$OUT/steps_warm.jsonl
: > $OUT/rows_warm.jsonl
start_server warm || exit 1
python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model $MODEL --rows-out $OUT/rows_warm.jsonl \
  sweep --batch 16 --prompt 128 --out 128 --warmup 1 --repeats 2 2>&1 | tail -3 || rc=1
stop_server
python3 $M/tools/served_warmcheck.py $OUT/steps_warm.jsonl 2>&1 | tail -6 || rc=1

# ---- runs 3, 4: prefill-admission knobs at B=16 128/128
for v in nointerleave mnbt2048; do
  export NEMOCHONK_STEP_LOG=$OUT/steps_$v.jsonl
  : > $OUT/rows_$v.jsonl
  if [ $v = nointerleave ]; then export TT_EXTRA='"decode_interleave_enabled":false,'; unset MAX_BATCHED_TOKENS
  else unset TT_EXTRA; export MAX_BATCHED_TOKENS=2048; fi
  start_server $v || { rc=1; continue; }
  python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model $MODEL --rows-out $OUT/rows_$v.jsonl \
    sweep --batch 16 --prompt 128 --out 128 --warmup 1 --repeats 3 2>&1 | tail -3 || rc=1
  stop_server
  echo "[served_warm] knob $v"
  python3 $M/tools/served_timeline.py $OUT/steps_$v.jsonl $OUT/rows_$v.jsonl --batch 16 --prompt 128 2>&1 | grep -E "^==|bench|prefill calls|steady window" || rc=1
done
unset TT_EXTRA MAX_BATCHED_TOKENS
trap - EXIT
du -sh $TT_METAL_CACHE; rm -rf $TT_METAL_CACHE  # this job's own JIT cache
echo "[served_warm] out $OUT rc=$rc"
exit $rc
