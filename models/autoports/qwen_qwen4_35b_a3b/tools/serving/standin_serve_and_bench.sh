#!/bin/bash
# Stand-in vLLM serving check on the P300 (1x2) target: start the OpenAI server with an in-tree
# tt_transformers-compatible Qwen3 adapter, wait for health, run client_bench.py, stop the server.
# Run it under devjob.sh (one device job: server + client + clean shutdown):
#   tools/devjob.sh 1500 900 logs/standin_serve.log -- tools/serving/standin_serve_and_bench.sh Qwen/Qwen3-0.6B 8712
# Never unset TT_VISIBLE_DEVICES / TT_MESH_GRAPH_DESC_PATH: they keep tt-metal on this run's two chips.
set -u
MODEL=${1:-Qwen/Qwen3-0.6B}
PORT=${2:-8712}
USERS=${3:-1,4,8,32}
EXTRA_ARGS=${EXTRA_ARGS:-}
# Qwen3 on a 1x2 mesh has no device sampler (vocab/2 > 64K topk width): default is host sampling.
TT_ADDITIONAL_CONFIG=${TT_ADDITIONAL_CONFIG:-'{"tt": {}}'}
ROOT=/home/vkovacevic/bringup-qwen4-p300/tt-metal
HERE=$ROOT/models/autoports/qwen_qwen4_35b_a3b/tools/serving
cd "$ROOT"
source python_env/bin/activate
: "${TT_VISIBLE_DEVICES:?}"; : "${TT_MESH_GRAPH_DESC_PATH:?}"
export PYTHONPATH=$ROOT
export HF_HOME=/home/vkovacevic/bringup-qwen4-p300/hf HF_HUB_OFFLINE=1
export HF_MODEL=$MODEL                       # ttt_compat ModelArgs reads weights from here
export TT_CACHE_PATH=/home/vkovacevic/bringup-qwen4-p300/tt_cache_standin
export MESH_DEVICE=P300                      # plugin + ttt_compat: (1,2) mesh
export TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_MODEL_CLASS_OVERRIDES="TTQwen3ForCausalLM=models.ttt_compat.tt.generator_vllm:QwenForCausalLM"
echo "[standin] $(date -u +%FT%TZ) env: TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES MESH_DEVICE=$MESH_DEVICE HF_MODEL=$HF_MODEL"

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
  --max-model-len 8192 --max-num-seqs 32 --block-size 64 \
  --async-scheduling --enable-prefix-caching \
  --additional-config "$TT_ADDITIONAL_CONFIG" \
  $EXTRA_ARGS &
SPID=$!

ok=0
for i in $(seq 1 180); do
  if ! kill -0 $SPID 2>/dev/null; then echo "[standin] server exited early"; break; fi
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then ok=1; break; fi
  sleep 5
done
RC=1
if [ $ok == 1 ]; then
  echo "[standin] $(date -u +%FT%TZ) server healthy"
  curl -s "http://127.0.0.1:$PORT/v1/models"; echo
  python "$HERE/client_bench.py" --url "http://127.0.0.1:$PORT" --model "$MODEL" --users "$USERS" | sed 's/^/[bench] /'
  RC=${PIPESTATUS[0]}
  if [ -n "${RUN_CHECKS:-}" ]; then
    python "$HERE/client_checks.py" --url "http://127.0.0.1:$PORT" --model "$MODEL" | sed 's/^/[checks] /'
    # plugin live-server smoke tests; --confcutdir keeps tests/conftest.py (imports vllm -> ttnn) out of this process
    (cd /home/vkovacevic/bringup-qwen4-p300/vllm-tt-plugin && timeout 900 python -m pytest ${PYTEST_SELECT:-tests/tt} -q -p no:cacheprovider \
       --confcutdir=tests/tt --deselect tests/tt/test_config.py --deselect tests/tt/test_tile_size.py \
       --ignore=tests/tt/test_config.py --ignore=tests/tt/test_tile_size.py --ignore=tests/tt/spec \
       --tt-server-url="http://127.0.0.1:$PORT" --tt-model-name="$MODEL" ${PYTEST_EXTRA:-} 2>&1 | tail -40 | sed 's/^/[pytest] /')
  fi
  curl -s "http://127.0.0.1:$PORT/metrics" | grep -E "^vllm:(num_preemptions_total|prompt_tokens_total|generation_tokens_total|prefix_cache_(queries|hits)_total)" | sed 's/^/[metrics] /'
fi
echo "[standin] $(date -u +%FT%TZ) stopping server"
kill -INT $SPID 2>/dev/null
for i in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
kill -0 $SPID 2>/dev/null && { echo "[standin] server did not stop, SIGKILL"; kill -KILL $SPID; RC=137; }
wait $SPID 2>/dev/null
# leftover engine processes of THIS server only (children were reparented): match our port
pgrep -f "EngineCore|vllm.entrypoints" -a | grep -- "--port $PORT" && echo "[standin] WARNING leftover processes"
echo "[standin] $(date -u +%FT%TZ) done rc=$RC"
exit $RC
