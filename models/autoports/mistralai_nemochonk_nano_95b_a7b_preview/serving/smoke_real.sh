#!/bin/bash
# One device job: start the real server, wait until ready, run a few requests (and optionally the API tests), stop it.
#   LANE=all bash tools/snapjob.sh smoke 2400 900 -- bash serving/smoke_real.sh [api]
set -u
ROOT=/home/ttuser/bringup-nemochonk-claude
M=$ROOT/tt-metal/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
PORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])")
export PORT NEMOCHONK_STATS_PATH=${NEMOCHONK_STATS_PATH:-$ROOT/runs/nemochonk-claude/stats_smoke.json}
bash $M/serving/serve.sh &
SPID=$!
trap 'kill -INT $SPID 2>/dev/null; sleep 20; kill -KILL $SPID 2>/dev/null' EXIT
for i in $(seq 1 360); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -q NemoChonk && break
  kill -0 $SPID 2>/dev/null || { echo "[smoke] server died"; exit 1; }
  sleep 10
done
echo "[smoke] server ready on $PORT after $((i*10)) s"
req() { curl -s -m 900 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$1"; echo; }
t0=$(date +%s.%N)
req '{"model":"mistralai/NemoChonk-Nano-95B-A7B-Preview","messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}' | python3 -c "import json,sys;d=json.load(sys.stdin);print('[smoke] A', repr(d['choices'][0]['message']), d['usage'])" 2>&1
t1=$(date +%s.%N); echo "[smoke] A took $(echo "$t1-$t0"|bc) s"
req '{"model":"mistralai/NemoChonk-Nano-95B-A7B-Preview","messages":[{"role":"user","content":"Name three primary colors."}],"max_tokens":200,"temperature":0.7,"top_k":20,"seed":7,"reasoning_effort":"low"}' | python3 -c "import json,sys;d=json.load(sys.stdin);m=d['choices'][0]['message'];print('[smoke] B reasoning', repr((m.get('reasoning') or m.get('reasoning_content') or '')[:300]));print('[smoke] B content', repr(m['content'][:300]), d['usage'])" 2>&1
t2=$(date +%s.%N); echo "[smoke] B took $(echo "$t2-$t1"|bc) s"
cat "$NEMOCHONK_STATS_PATH" 2>/dev/null; echo
if [ "${1:-}" = prefix ]; then
  python3 $M/serving/prefix_check.py $PORT
  cat "$NEMOCHONK_STATS_PATH" 2>/dev/null; echo
fi
if [ "${1:-}" = api ]; then
  bash $M/tools/api_tests.sh $PORT mistralai/NemoChonk-Nano-95B-A7B-Preview $ROOT/runs/nemochonk-claude/api_$(date +%H%M) 2>&1 | tail -30
fi
