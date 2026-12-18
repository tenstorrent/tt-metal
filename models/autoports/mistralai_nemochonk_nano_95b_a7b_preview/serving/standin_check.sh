#!/bin/bash
# One device job: start the stand-in server, chat request, 128/128 point, API tests, stop server.
# bash tools/devjob.sh standin_check 3000 900 -- bash serving/standin_check.sh
set -u
M=/home/ttuser/bringup-nemochonk-claude/tt-metal/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
OUT=${OUT:-/home/ttuser/bringup-nemochonk-claude/runs/nemochonk-claude/standin}
mkdir -p $OUT
export PORT=${PORT:-8011}
bash $M/serving/standin_serve.sh > $OUT/server.log 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; sleep 5; pkill -P $SP 2>/dev/null; true' EXIT
for i in $(seq 1 360); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -50 $OUT/server.log; exit 1; }
  sleep 5; echo "waiting for server ($i)"; tail -n 1 $OUT/server.log | cut -c1-200
done
source /home/ttuser/bringup-nemochonk-claude/tt-metal/python_env/bin/activate
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"meta-llama/Llama-3.1-8B-Instruct","messages":[{"role":"user","content":"What is 2+3? Answer briefly."}],"max_tokens":400,"temperature":0}' | tee $OUT/chat.json | head -c 1500; echo
python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model meta-llama/Llama-3.1-8B-Instruct --json-out $OUT/point128.json point128 2>&1 | tee $OUT/point128.log
bash $M/tools/api_tests.sh $PORT meta-llama/Llama-3.1-8B-Instruct $OUT/api 2>&1 | tee $OUT/api.log
echo CHECK_DONE
