#!/bin/bash
# Qwen4-35B-A3B vLLM server + client checks + clean stop, as ONE device job:
#   tools/devjob.sh 3600 900 logs/serve_qwen4.log -- tools/serving/qwen4_serve.sh <port>
# Env: QWEN4_DECODE_BACKEND (scaffold|fused), MAX_MODEL_LEN, QWEN4_KV_TOKENS, TT_ADDITIONAL_CONFIG, CHECKS (checks
# script args, e.g. --quick), EXTRA_ARGS. Never unset TT_VISIBLE_DEVICES / TT_MESH_GRAPH_DESC_PATH.
set -u
PORT=${1:-8731}
ROOT=${QWEN4_ROOT:-/home/vkovacevic/bringup-qwen4-p300/tt-metal}   # QWEN4_ROOT: frozen snapshot (tools/frozen_root.sh)
M=$ROOT/models/autoports/qwen_qwen4_35b_a3b
SNAP=/home/vkovacevic/bringup-qwen4-p300/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8
CFG=$M/serve_config
cd "$ROOT"
source python_env/bin/activate
: "${TT_VISIBLE_DEVICES:?}"; : "${TT_MESH_GRAPH_DESC_PATH:?}"
export PYTHONPATH=$ROOT TT_METAL_RUNTIME_ROOT=$ROOT
export HF_HOME=/home/vkovacevic/bringup-qwen4-p300/hf HF_HUB_OFFLINE=1
# allocation tracker on by default (QWEN4_TRACE_ALLOC_TRACKING=0 only for labelled diagnostic runs)
export MESH_DEVICE=P300 TT_METAL_TRACE_ALLOC_TRACKING=${QWEN4_TRACE_ALLOC_TRACKING:-1}
export QWEN4_DECODE_BACKEND=${QWEN4_DECODE_BACKEND:-scaffold}
export TT_MODEL_CLASS_OVERRIDES="Qwen4MoeForConditionalGeneration=models.autoports.qwen_qwen4_35b_a3b.tt.generator_vllm:Qwen4ForCausalLM"
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
if [ "$QWEN4_DECODE_BACKEND" == "fused" ]; then
  DEF_TT='{"tt": {"sample_on_device_mode": "decode_only", "trace_mode": "decode_only", "trace_region_size": 268435456, "worker_l1_size": 1386560}}'
else
  DEF_TT='{"tt": {"trace_mode": "none", "worker_l1_size": 1386560}}'   # scaffold: untraced, host-sampled
fi
TT_ADDITIONAL_CONFIG=${TT_ADDITIONAL_CONFIG:-$DEF_TT}
[ -f "$CFG/config.json" ] || python "$M/tools/serving/make_served_config.py" "$SNAP" "$CFG"
echo "[serve] $(date -u +%FT%TZ) backend=$QWEN4_DECODE_BACKEND port=$PORT max_model_len=$MAX_MODEL_LEN tt=$TT_ADDITIONAL_CONFIG"

# --enable-prompt-embeds: the only switch that makes vLLM 0.32's chat path call apply_chat_template(tokenize=True),
# i.e. the reference encoding_qwen4 ids; without it vLLM renders text and re-tokenizes it (control-token strings in
# content become control tokens, segment boundaries merge): SERVING_NOTES 7.5. The TT platform still rejects
# actual prompt_embeds inputs.
python -m vllm.entrypoints.openai.api_server --model "$SNAP" --hf-config-path "$CFG" \
  --served-model-name Qwen/Qwen4-35B-A3B --tokenizer "$SNAP" --trust-remote-code \
  --chat-template "$SNAP/tokenizer-compat/chat_template.jinja" --host 127.0.0.1 --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 32 --block-size 64 --max-num-batched-tokens 8192 \
  --async-scheduling --enable-prefix-caching --enable-prompt-tokens-details \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --enable-prompt-embeds \
  --additional-config "$TT_ADDITIONAL_CONFIG" ${EXTRA_ARGS:-} &
SPID=$!

ok=0
for i in $(seq 1 1080); do
  if ! kill -0 $SPID 2>/dev/null; then echo "[serve] server exited early"; break; fi
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then ok=1; break; fi
  sleep 5
done
RC=1
if [ $ok == 1 ]; then
  echo "[serve] $(date -u +%FT%TZ) server healthy"
  curl -s "http://127.0.0.1:$PORT/v1/models" | grep -q "Qwen/Qwen4-35B-A3B" || { echo "[serve] port $PORT does not serve our model"; }
  [ "${CHECKS:-}" == "none" ] || python "$M/tools/serving/qwen4_checks.py" --url "http://127.0.0.1:$PORT" --model Qwen/Qwen4-35B-A3B ${CHECKS:-} \
    2>&1 | sed 's/^/[checks] /'
  RC=${PIPESTATUS[0]}
  if [ -n "${PROBE:-}" ]; then  # served-check probe (PROBE = its extra args, e.g. "--n 10")
    python "$M/tools/serving/qwen4_probe.py" --url "http://127.0.0.1:$PORT" --model Qwen/Qwen4-35B-A3B $PROBE \
      2>&1 | sed 's/^/[probe] /'
    [ ${PIPESTATUS[0]} == 0 ] || RC=1
  fi
  if [ -n "${EVAL_CMD:-}" ]; then  # e.g. an eval runner; gets PORT / BASE_URL; its rc becomes the job's
    echo "[serve] $(date -u +%FT%TZ) eval: $EVAL_CMD"
    PORT=$PORT BASE_URL="http://127.0.0.1:$PORT/v1" bash -c "$EVAL_CMD" 2>&1 | sed 's/^/[eval] /'
    [ ${PIPESTATUS[0]} == 0 ] || RC=1
    echo "[serve] $(date -u +%FT%TZ) eval done"
  fi
  curl -s "http://127.0.0.1:$PORT/metrics" | grep -E "^vllm:(num_preemptions_total|prompt_tokens_total|generation_tokens_total|prefix_cache_(queries|hits)_total)" | sed 's/^/[metrics] /'
fi
echo "[serve] $(date -u +%FT%TZ) stopping server"
kill -INT $SPID 2>/dev/null
for i in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
kill -0 $SPID 2>/dev/null && { echo "[serve] server did not stop, SIGKILL"; kill -KILL $SPID; RC=137; }
wait $SPID 2>/dev/null
pgrep -f "EngineCore|vllm.entrypoints" -a | grep -- "--port $PORT" && echo "[serve] WARNING leftover processes"
echo "[serve] $(date -u +%FT%TZ) done rc=$RC"
exit $RC
