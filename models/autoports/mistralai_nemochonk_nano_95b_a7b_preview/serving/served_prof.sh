#!/bin/bash
# One device job: the served B=16 gap (served 25.1 ms/token vs the generator's 21.2 ms/step, served_b16 at 9edcbb3).
# Real server (MAX_NUM_SEQS=16, serve.sh defaults) with the adapter's host timeline (NEMOCHONK_STEP_LOG, tt/step_log.py)
# and stats file as in served_b16; served_bench sweep at batch 16 / prompt 128 / out 128 (1 warm-up, 3 repeats, then one
# cProfiled wave), then batch 1 / prompt 128 (2 repeats); tools/served_timeline.py splits ms/token into the steady step,
# prefill/re-capture interleave and chunk merging, and the adapter vs host time per step.
#   LANE=all bash tools/snapjob.sh served_prof 2400 900 -- bash serving/served_prof.sh
set -u
set -o pipefail
ROOT=/home/ttuser/bringup-nemochonk-claude
M=${SNAP:-$ROOT/tt-metal}/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
PORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])")
OUT=$ROOT/runs/nemochonk-claude/served_prof_$(date -u +%H%M)
mkdir -p $OUT
export PORT MAX_NUM_SEQS=${MAX_NUM_SEQS:-16} NEMOCHONK_STATS_PATH=$OUT/stats.json
export NEMOCHONK_STEP_LOG=$OUT/steps.jsonl NEMOCHONK_CPROFILE=$OUT/engine.pstats
source $ROOT/tt-metal/python_env/bin/activate
bash $M/serving/serve.sh > $OUT/server.log 2>&1 &
SPID=$!
trap 'kill -INT $SPID 2>/dev/null; sleep 20; kill -KILL $SPID 2>/dev/null' EXIT
for i in $(seq 1 360); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -q NemoChonk && break
  kill -0 $SPID 2>/dev/null || { echo "[served_prof] server died"; tail -30 $OUT/server.log; exit 1; }
  sleep 10
done
echo "[served_prof] server ready on $PORT after $((i*10)) s; out $OUT"
B="python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model mistralai/NemoChonk-Nano-95B-A7B-Preview --rows-out $OUT/rows.jsonl"
rc=0
$B --json-out $OUT/b16.json --profile-flag $NEMOCHONK_CPROFILE sweep --batch 16 --prompt 128 --out 128 --warmup 1 --repeats 3 2>&1 | tail -6 || rc=1
$B --json-out $OUT/b1.json sweep --batch 1 --prompt 128 --out 128 --warmup 1 --repeats 2 2>&1 | tail -4 || rc=1
cat $NEMOCHONK_STATS_PATH; echo
grep -E "TT async decode|TT submissions" $OUT/server.log | tail -2
# the step log flushes every 256 records or at the first call 0.5 s after the last flush: two small requests 1 s apart
for k in 1 2; do curl -s -m 60 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"mistralai/NemoChonk-Nano-95B-A7B-Preview","prompt":"flush","max_tokens":2}' > /dev/null; sleep 1; done
kill -INT $SPID 2>/dev/null; wait $SPID 2>/dev/null; trap - EXIT
python3 $M/tools/served_timeline.py $OUT/steps.jsonl $OUT/rows.jsonl --batch 16 --prompt 128 --pstats $NEMOCHONK_CPROFILE 2>&1 | head -120 || rc=1
python3 $M/tools/served_timeline.py $OUT/steps.jsonl $OUT/rows.jsonl --batch 1 --prompt 128 2>&1 | head -30 || rc=1
echo "[served_prof] rc=$rc"
exit $rc
