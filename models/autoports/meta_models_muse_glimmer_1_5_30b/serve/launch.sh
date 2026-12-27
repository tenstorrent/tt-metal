#!/bin/bash
# launch.sh [--standin | --standin-board] [--port N] [-- extra vllm flags]: start the server, return once it is healthy.
#   default          the model, through tools/devjob.sh (it waits for the board lock and holds it until stop.sh)
#   --standin        the toy model of tt/standin.py on a fake ttnn: the whole served path without touching the boards
#   --standin-board  the toy model with the real ttnn: opens and closes the mesh, holds the board lock
# Every setting below can be overridden from the environment. Files: $RUN (server.log, replies.jsonl, stats.json, ...).
#
# Chunking. A step is all prefill or all decode, so while prompts arrive each running user gets DECODE_STEPS tokens per
# PREFILL_STEPS chunks:  tokens/s per user = DECODE_STEPS / (PREFILL_STEPS * CHUNK / prefill_rate + DECODE_STEPS * step).
# The spec's floor under mixed load is 5 tokens/s. On the stand-in at an assumed 12 ms step and 12,000 prefill tokens/s,
# four 32K prompts at once: 4096 / 1 / 2 leaves the slowest user 4.4 tokens/s in its worst 5 s, 4096 / 1 / 4 leaves 8.8 and
# costs the prompts 4 % of their first-token time. Set it again from the model's own rates. A lone prompt runs its chunks
# back to back.
set -eu
M=$(cd "$(dirname "$0")/.." && pwd); CK=$(cd "$M/../../.." && pwd); W=$(dirname "$CK")
MODE=model PORT=${PORT:-8000}
while [ $# -gt 0 ]; do case $1 in
  --standin) MODE=standin; shift;; --standin-board) MODE=standin-board; shift;;
  --port) PORT=$2; shift 2;; --) shift; break;; *) echo "launch.sh: unknown option $1" >&2; exit 2;; esac; done
MODEL=${MODEL:-meta-models/Muse-Glimmer-1.5-30B}
export HF_HOME=${HF_HOME:-$W/hf} HF_HUB_OFFLINE=1
SNAP=${SNAP:-$(ls -d "$HF_HOME"/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/* | head -1)}
CONTEXT=${CONTEXT:-1048576} USERS=${USERS:-16} BLOCK=${BLOCK:-128}
CHUNK=${CHUNK:-4096} PREFILL_STEPS=${PREFILL_STEPS:-1} DECODE_STEPS=${DECODE_STEPS:-4}
SPECULATE=${SPECULATE:-1} # 1: draft with the DFlash-2 model (tt/speculator.py); a request with logit_bias or min_p takes no drafts
TRACE_REGION=${TRACE_REGION:-200000000} L1_SMALL=${L1_SMALL:-0} # as tt/device.py
HOST=${HOST:-127.0.0.1} HEALTH_S=${HEALTH_S:-2400} LIMIT_S=${LIMIT_S:-172800}
RUN=${RUN:-$W/work/serve/run-$PORT}
mkdir -p "$RUN"
if [ -f "$RUN/pid" ] && kill -0 "$(cat "$RUN/pid")" 2>/dev/null; then
  echo "launch.sh: $RUN already has a server (pid $(cat "$RUN/pid")); stop.sh --port $PORT first" >&2; exit 1; fi
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then echo "launch.sh: port $PORT is taken" >&2; exit 1; fi

A=models.autoports.meta_models_muse_glimmer_1_5_30b.tt
export PYTHONPATH="$CK:$M/serve" MESH_DEVICE=P300x2 TT_METAL_HOME=$CK TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_MODEL_CLASS_OVERRIDES="MuseGlimmerTextForCausalLM=$A.generator_vllm:MuseGlimmerForCausalLM"
export MUSE_TT_CACHE=${MUSE_TT_CACHE:-$W/work/tt_cache}
# The bfp8 weights are rounded with error feedback (reference/gptq.py), once per installation: about 1 h 45 min on 8 cores and 50 GB, which
# can be deleted when the server has made its own copy in MUSE_TT_CACHE. MUSE_ROUNDED= (empty) serves plainly rounded weights: no wait, less exact
export MUSE_ROUNDED=${MUSE_ROUNDED-$W/work/ref/gptq_bf8}
export MUSE_KV_POOL_TOKENS=${MUSE_KV_POOL_TOKENS:-1048576}
export MUSE_REPLY_LOG=${MUSE_REPLY_LOG:-$RUN/replies.jsonl} MUSE_STATS_FILE=${MUSE_STATS_FILE:-$RUN/stats.json}
export MUSE_SPECULATE=$SPECULATE
# An idle connection stays open for 75 s: vLLM's 5 s are what common clients also use, and a request sent as the server hangs up is lost
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75
export VLLM_SERVER_DEV_MODE=1 VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1 # /reset_prefix_cache; loopback only
JOB=("$M/tools/devjob.sh" -t "$LIMIT_S" -w "$LIMIT_S" -n "serve-$PORT" --)
case $MODE in
  standin) JOB=(); export PYTHONPATH="$M/serve/fake_ttnn:$PYTHONPATH" MUSE_GENERATOR=$A.standin:Generator;;
  standin-board) export MUSE_GENERATOR=$A.standin:Generator;;
esac

if [ "$MODE" = model ] && [ -n "$MUSE_ROUNDED" ] && [ ! -f "$MUSE_ROUNDED/lm_head.safetensors" ] &&
  [ "$(find "$MUSE_TT_CACHE" -name '*.ef.bfp8.tensorbin' 2>/dev/null | wc -l)" -lt 105 ]; then # 2 per layer and the head
  echo "launch.sh: rounding the weights, once (about 1 h 45 min; stopped, it goes on where it was); progress in $RUN/rounding.log"
  (cd "$M/reference" && REF_THREADS=${REF_THREADS:-8} "$CK/python_env/bin/python" gptq.py --texts calib.json --out "$MUSE_ROUNDED") > "$RUN/rounding.log" 2>&1 || {
    echo "launch.sh: the rounding failed:" >&2; tail -5 "$RUN/rounding.log" >&2; exit 1; }
fi
SPEC=()
[ "$SPECULATE" = 1 ] && SPEC=(--speculative-config '{"method": "custom_class", "model": "vllm_tt_plugin.model_owned_drafter", "num_speculative_tokens": 15}')
CMD=("$CK/python_env/bin/python" -m vllm.entrypoints.cli.main serve "$SNAP" --served-model-name "$MODEL"
  --host "$HOST" --port "$PORT"
  --hf-overrides '{"architectures": ["MuseGlimmerTextForCausalLM"]}'
  --max-model-len "$CONTEXT" --max-num-seqs "$USERS" --block-size "$BLOCK"
  --enable-chunked-prefill --max-num-batched-tokens "$CHUNK"
  --async-scheduling --enable-prefix-caching --enable-prompt-tokens-details --enable-force-include-usage
  --chat-template "$M/serve/chat_template.jinja" --chat-template-content-format openai  # vLLM's guess, "string", puts a newline between text parts
  --reasoning-parser-plugin "$M/serve/muse_parsers.py" --reasoning-parser muse_served
  --tool-parser-plugin "$M/serve/muse_parsers.py" --tool-call-parser muse_served --enable-auto-tool-choice
  --middleware reply_log.ReplyLog
  --structured-outputs-config.backend xgrammar
  --additional-config "{\"tt\": {\"sample_on_device_mode\": \"all\", \"trace_mode\": \"all\", \"trace_region_size\": $TRACE_REGION, \"l1_small_size\": $L1_SMALL, \"decode_interleave_prefill_steps\": $PREFILL_STEPS, \"decode_interleave_decode_steps\": $DECODE_STEPS}}"
  "${SPEC[@]}" "$@")
{ echo "# $(date -u +%FT%TZ) mode=$MODE commit=$(cat "$CK/SNAP_COMMIT" 2>/dev/null || git -C "$CK" rev-parse --short HEAD) plugin=$(git -C "$W/vllm-tt-plugin" rev-parse --short HEAD)"
  env | grep -E '^(MUSE_|TT_|MESH_DEVICE|VLLM_|HF_HOME|PYTHONPATH)' | sort; printf '%q ' "${CMD[@]}"; echo; } > "$RUN/command.txt"
cd "$RUN"
[ ! -s "$RUN/server.log" ] || mv "$RUN/server.log" "$RUN/server.log.1" # the last server's, for what is noticed only later
setsid "${JOB[@]}" "${CMD[@]}" > "$RUN/server.log" 2>&1 < /dev/null &
P=$!; echo $P > "$RUN/pid"
t0=$(date +%s)
until curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null; do
  kill -0 $P 2>/dev/null || { echo "launch.sh: the server exited; $RUN/server.log:" >&2; tail -25 "$RUN/server.log" >&2; rm -f "$RUN/pid"; exit 1; }
  [ $(($(date +%s) - t0)) -gt "$HEALTH_S" ] && { echo "launch.sh: not healthy after $HEALTH_S s" >&2; "$M/serve/stop.sh" --port "$PORT"; exit 1; }
  sleep 2
done
grep -q "Applied TT_MODEL_CLASS_OVERRIDES: TTMuseGlimmerTextForCausalLM" "$RUN/server.log" || {
  echo "launch.sh: the adapter override was not applied" >&2; "$M/serve/stop.sh" --port "$PORT"; exit 1; }
now=$(cd "$M/tt" && find . -name '*.py' -o -name '*.cpp' -o -name '*.hpp' | sed 's|^\./||' | LC_ALL=C sort | tr '\n' '\0' | xargs -0 cat | sha256sum | cut -c1-16)
grep -q "MUSE_SOURCE loaded $now warmed up $now" "$RUN/server.log" || { # see source_hash in tt/generator_vllm.py
  echo "launch.sh: the server loaded other sources than tt/ holds now ($now): $(grep -o 'MUSE_SOURCE.*' "$RUN/server.log")" >&2
  "$M/serve/stop.sh" --port "$PORT"; exit 1; }
echo "serving $MODEL ($MODE) on port $PORT after $(($(date +%s) - t0)) s; files in $RUN"
