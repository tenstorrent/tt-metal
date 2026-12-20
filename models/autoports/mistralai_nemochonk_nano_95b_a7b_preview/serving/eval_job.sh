#!/bin/bash
# One device job for evals: start the real server, put the reply-log proxy (evals/logproxy.py) in front of it, run the
# named evals (or 'api': the 22 API tests, 'bench': served speed points, 'long': one 32K and one 128K prompt) one after another through evals/run_evals.sh (card setup), and record per eval: the server's
# sampling/trace stats before and after (host share of decode steps), vLLM /metrics before and after, wall time.
#   LANE=all MAX_NUM_SEQS=16 bash tools/snapjob.sh evals 36000 3600 -- bash serving/eval_job.sh gpqa10 swe-short
set -u -o pipefail
ROOT=/home/ttuser/bringup-nemochonk-claude
# inside tools/snapjob.sh run the frozen snapshot's scripts and tools ($SNAP), never the live working tree
M=${SNAP:-$ROOT/tt-metal}/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview
port() { python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])"; }
PORT=$(port); PPORT=$(port)
TAGDIR=$ROOT/evaldata/runs/served_$(date -u +%Y%m%dT%H%MZ)
mkdir -p $TAGDIR
export PORT NEMOCHONK_STATS_PATH=$TAGDIR/stats.json
source $ROOT/tt-metal/python_env/bin/activate
# server output also to the job log: the device-job watchdog sees progress (sampling stats every 20 steps)
bash $M/serving/serve.sh > >(tee $TAGDIR/server.log) 2>&1 &
SPID=$!
PY=$ROOT/evalenv/bin/python
$PY $M/evals/logproxy.py --upstream http://127.0.0.1:$PORT --port $PPORT --log $TAGDIR/replies_proxy.jsonl \
  > $TAGDIR/proxy.log 2>&1 &
PRX=$!
trap 'kill $PRX 2>/dev/null; kill -INT $SPID 2>/dev/null; sleep 20; kill -KILL $SPID 2>/dev/null' EXIT
for i in $(seq 1 360); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -q NemoChonk && break
  kill -0 $SPID 2>/dev/null || { echo "[evals] server died"; tail -50 $TAGDIR/server.log; exit 1; }
  sleep 10
done
echo "[evals] server ready on $PORT (proxy $PPORT) after $((i*10)) s; logs in $TAGDIR"
env | grep -E "^(MAX_NUM_SEQS|MAX_MODEL_LEN|NEMOCHONK_|WORKER_L1|PREFIX)" | sort > $TAGDIR/server_env.txt
for ev in "$@"; do
  t0=$(date +%s)
  cp $NEMOCHONK_STATS_PATH $TAGDIR/stats_before_$ev.json 2>/dev/null
  curl -s http://127.0.0.1:$PORT/metrics > $TAGDIR/metrics_before_$ev.txt
  case $ev in
    # API parameter tests (tt-inference-server's 22) straight at the server
    api) bash $M/tools/api_tests.sh $PORT $MODEL $TAGDIR/api 2>&1 | tail -30 ;;
    # served speed: 128/128 at 1 user, then batch 1 and 16 x prompts 128 and 4096 (the run_spec points)
    bench) python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model $MODEL --json-out $TAGDIR/point128.json \
             point128 2>&1 | tail -15
           python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model $MODEL --json-out $TAGDIR/sweep.json \
             sweep --batch 1,16 --prompt 128,4096,32768 --out 128 --repeats 1 2>&1 | tail -15 ;;
    # long prompts through the server: one request each of 32K and 128K random tokens, 16 out (TTFT; no OOM / hang)
    long) python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model $MODEL --json-out $TAGDIR/long.json \
             sweep --batch 1 --prompt 32768,131072 --out 16 --repeats 1 --warmup 0 2>&1 | tail -8 ;;
    *) BASE_URL=http://127.0.0.1:$PPORT/v1 MODEL=$MODEL TAG=served bash $M/evals/run_evals.sh $ev 2>&1 | tail -25 ;;
  esac
  curl -s http://127.0.0.1:$PORT/metrics > $TAGDIR/metrics_after_$ev.txt
  cp $NEMOCHONK_STATS_PATH $TAGDIR/stats_after_$ev.json 2>/dev/null
  echo "[evals] $ev wall $(( $(date +%s) - t0 )) s"
  echo "$ev $(( $(date +%s) - t0 ))" >> $TAGDIR/walls.txt
  kill -0 $SPID 2>/dev/null || { echo "[evals] server died during $ev"; tail -80 $TAGDIR/server.log; exit 1; }
done
