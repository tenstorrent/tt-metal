#!/bin/bash
# Serve google/gemma-4-12B-it on this run's p150 chip with pinned flags.
#
#   scripts/serve.sh start [--standin] [--name TAG] [--max-num-seqs N] [--max-model-len L] [--timeout S]
#                          [--prefill-trace]   (traced one-row prefill, GEMMA4_PREFILL_TRACE=1, 356 MB trace region)
#   scripts/serve.sh stop  [--name TAG]
#   scripts/serve.sh status [--name TAG]
#
# start: picks two free ports (vLLM, and the reply-log proxy that clients use), runs vLLM as a device job under
# scripts/devjob.sh (lock, watchdog, reset on unclean exit) with a bounded timeout, starts the reply-log proxy, waits
# until /v1/models on the proxy serves this run's model, and writes $RUN_DIR/server.env (URL, ports, PIDs, logs).
# stop: stops only the processes recorded in this run's PID files (never another run's server).
#
# Logs per server run: $RUN_DIR/server.log (vLLM, with the devjob header), $RUN_DIR/replies.jsonl (every reply body),
# $RUN_DIR/stats.json (adapter counters: host-sampled decode steps, uploads, captures), $RUN_DIR/flags.json.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=$(cd "$HERE/.." && pwd)
TT_METAL=$(cd "$MODEL_DIR/../../.." && pwd)
WORK=/home/ttuser/bringup-gemma4-12b-p150/work
PY=$TT_METAL/python_env/bin/python
CMD=${1:-}; shift || true
NAME=main; STANDIN=0; MAX_SEQS=16; MAX_BATCHED=${MAX_BATCHED:-4096}; MAX_LEN=262144; TIMEOUT=14400; THINK=default; PTRACE=0; SNAP=; STALL=
while [ $# -gt 0 ]; do
  case $1 in
    --standin) STANDIN=1 ;;
    --name) NAME=$2; shift ;;
    --max-num-seqs) MAX_SEQS=$2; shift ;;
    --max-num-batched-tokens) MAX_BATCHED=$2; shift ;;
    --max-model-len) MAX_LEN=$2; shift ;;
    --timeout) TIMEOUT=$2; shift ;;
    --no-thinking) THINK=off ;;
    --prefill-trace) PTRACE=1 ;;
    --stall) STALL=$2; shift ;;  # watchdog silence limit (s); default = --timeout (idle servers log nothing)
    --snapshot) SNAP=$2; shift ;;  # commit: serve the model folder exported at it (frozen against tree edits)
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
RUN_DIR=$WORK/serve/$NAME
SERVED_NAME=google/gemma-4-12B-it
HF_SNAPSHOT=/home/ttuser/bringup-gemma4-12b-p150/hf/hub/models--google--gemma-4-12B-it/snapshots/43c9d014b231474fa7212dbb48a762566c2b255d

free_port() { "$PY" - <<'EOF'
import socket
s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()
EOF
}

stop() {
  [ -f "$RUN_DIR/server.env" ] || { echo "no server recorded in $RUN_DIR"; return 0; }
  # shellcheck disable=SC1091
  . "$RUN_DIR/server.env"
  if [ -n "${PROXY_PID:-}" ] && kill -0 "$PROXY_PID" 2>/dev/null; then kill "$PROXY_PID"; fi
  if [ -n "${DEVJOB_PID:-}" ] && kill -0 "$DEVJOB_PID" 2>/dev/null; then
    # devjob runs vLLM in its own session (setsid); its process group id is the timeout wrapper's pid.
    VPID=$(pgrep -P "$DEVJOB_PID" -f "timeout --signal=TERM" | head -1)
    # SIGINT to the API server itself (not to the timeout wrapper, whose --kill-after would SIGKILL a slow shutdown
    # and make devjob reset the card): vLLM shuts the engine down and closes the device cleanly.
    APIPID=$([ -n "$VPID" ] && pgrep -P "$VPID" | head -1)
    if [ -n "$APIPID" ]; then kill -INT "$APIPID" 2>/dev/null; fi
    for _ in $(seq 1 60); do kill -0 "$DEVJOB_PID" 2>/dev/null || break; sleep 2; done
    if kill -0 "$DEVJOB_PID" 2>/dev/null && [ -n "$VPID" ]; then kill -TERM -- -"$VPID" 2>/dev/null; fi
    for _ in $(seq 1 30); do kill -0 "$DEVJOB_PID" 2>/dev/null || break; sleep 2; done
    if kill -0 "$DEVJOB_PID" 2>/dev/null && [ -n "$VPID" ]; then kill -KILL -- -"$VPID" 2>/dev/null; fi
    for _ in $(seq 1 60); do kill -0 "$DEVJOB_PID" 2>/dev/null || break; sleep 2; done
  fi
  echo "stopped $NAME (devjob $DEVJOB_PID, proxy $PROXY_PID); log $SERVER_LOG"
  mv "$RUN_DIR/server.env" "$RUN_DIR/server.env.stopped"
}

case $CMD in
  stop) stop; exit 0 ;;
  status) cat "$RUN_DIR/server.env" 2>/dev/null || echo "not running"; exit 0 ;;
  start) ;;
  *) sed -n 2,15p "$0"; exit 2 ;;
esac

if [ -f "$RUN_DIR/server.env" ]; then echo "$RUN_DIR/server.env exists: stop it first" >&2; exit 1; fi
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RUN_DIR/$STAMP"
LOGDIR=$RUN_DIR/$STAMP
VPORT=$(free_port); PPORT=$(free_port)
while [ "$PPORT" = "$VPORT" ]; do PPORT=$(free_port); done

CORE=fused; [ $STANDIN = 1 ] && CORE=standin
# --snapshot COMMIT: export the model folder at COMMIT and put it first on PYTHONPATH (`models` is a namespace
# package, so models.autoports.google_gemma_4_12b_it resolves to the copy; kernels are found next to its files).
PYPATH_PRE=
if [ -n "$SNAP" ]; then
  SNAP=$(git -C "$TT_METAL" rev-parse --short=11 "$SNAP") || exit 2
  SNAPDIR=$WORK/snap/$SNAP
  if [ ! -d "$SNAPDIR/models/autoports/google_gemma_4_12b_it" ]; then
    mkdir -p "$SNAPDIR"
    git -C "$TT_METAL" archive "$SNAP" models/autoports/google_gemma_4_12b_it | tar -x -C "$SNAPDIR" || exit 2
  fi
  PYPATH_PRE="$SNAPDIR:"
fi
ARCH=Gemma4P150ForCausalLM
TRACE_REGION=100000000; [ $PTRACE = 1 ] && TRACE_REGION=356000000
# worker L1 as every opener of the model (tt/l1cfg.py: kernel-config ring size; GEMMA4_CFG_RING_EXTRA overrides)
L1CFG=$MODEL_DIR/tt/l1cfg.py; [ -n "$SNAP" ] && L1CFG=$SNAPDIR/models/autoports/google_gemma_4_12b_it/tt/l1cfg.py
WL1=0; [ -f "$L1CFG" ] && { WL1=$(python3 "$L1CFG") || exit 2; }  # snapshots before 570b3634008: default L1
WL1_CFG=; [ "$WL1" != 0 ] && WL1_CFG=', "worker_l1_size": '$WL1
TT_CFG='{"tt": {"sample_on_device_mode": "all", "trace_mode": "all", "trace_region_size": '$TRACE_REGION', "enable_model_warmup": true'$WL1_CFG'}}'
CHAT_KW=()
[ $THINK = off ] && CHAT_KW=(--default-chat-template-kwargs '{"enable_thinking": false}')
ARGS=(
  serve "$HF_SNAPSHOT"
  --served-model-name "$SERVED_NAME"
  --host 127.0.0.1 --port "$VPORT"
  --hf-overrides "{\"architectures\": [\"$ARCH\"]}"
  --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS" --block-size 32
  --max-num-batched-tokens "$MAX_BATCHED"  # prefill chunk per step: 4096 (served A/B: TTFT -10% at 4K, -12% at 32K, decode same)
  --enable-prefix-caching --async-scheduling --enable-prompt-tokens-details
  --reasoning-parser gemma4 --tool-call-parser gemma4 --enable-auto-tool-choice
  --additional-config "$TT_CFG"
  --enable-log-requests --enable-log-outputs --max-log-len 2000
  "${CHAT_KW[@]}"
)
cat > "$LOGDIR/flags.json" <<EOF
{"argv": $("$PY" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${ARGS[@]}"),
 "core": "$CORE", "commit": "$(git -C "$TT_METAL" rev-parse HEAD)", "snapshot": "$SNAP",
 "plugin_commit": "$(git -C /home/ttuser/bringup-gemma4-12b-p150/vllm-tt-plugin rev-parse HEAD)",
 "max_num_seqs": $MAX_SEQS, "max_model_len": $MAX_LEN, "thinking": "$THINK", "prefill_trace": $PTRACE}
EOF

# Idle servers log nothing: the watchdog's silence limit is the server's timeout; client-side timeouts catch hangs.
STALL_S=${STALL:-$TIMEOUT} setsid "$HERE/devjob.sh" "$TIMEOUT" "$LOGDIR/server.log" -- env \
  MESH_DEVICE=P150 \
  HF_HOME=/home/ttuser/bringup-gemma4-12b-p150/hf HF_HUB_OFFLINE=1 \
  TT_METAL_TRACE_ALLOC_TRACKING=1 \
  TTNN_NANBEIGE_SAMPLING_TOP64=1 \
  VLLM_SERVER_DEV_MODE=1 \
  GEMMA4_CORE=$CORE \
  GEMMA4_PREFILL_TRACE=$PTRACE GEMMA4_TRACE_REGION=$TRACE_REGION \
  GEMMA4_STATS_FILE="$LOGDIR/stats.json" \
  TT_MODEL_CLASS_OVERRIDES="$ARCH=models.autoports.google_gemma_4_12b_it.tt.generator_vllm:$ARCH" \
  PYTHONPATH="$PYPATH_PRE$TT_METAL${PYTHONPATH:+:$PYTHONPATH}" \
  "$TT_METAL/python_env/bin/vllm" "${ARGS[@]}" > /dev/null 2>&1 &
DEVJOB_PID=$!
"$PY" "$HERE/reply_log_proxy.py" --listen-port "$PPORT" --upstream "http://127.0.0.1:$VPORT" \
  --log "$LOGDIR/replies.jsonl" > "$LOGDIR/proxy.log" 2>&1 &
PROXY_PID=$!
cat > "$RUN_DIR/server.env" <<EOF
URL=http://127.0.0.1:$PPORT
VLLM_URL=http://127.0.0.1:$VPORT
MODEL=$SERVED_NAME
DEVJOB_PID=$DEVJOB_PID
PROXY_PID=$PROXY_PID
SERVER_LOG=$LOGDIR/server.log
REPLY_LOG=$LOGDIR/replies.jsonl
STATS=$LOGDIR/stats.json
LOGDIR=$LOGDIR
CORE=$CORE
EOF
echo "starting $NAME ($CORE core): devjob $DEVJOB_PID, log $LOGDIR/server.log"
# Wait for the device lock and startup (bounded by the devjob timeout).
DEADLINE=$(( $(date +%s) + ${SERVE_WAIT_S:-5400} ))
while :; do
  if ! kill -0 "$DEVJOB_PID" 2>/dev/null; then
    echo "server exited during startup; see $LOGDIR/server.log" >&2; tail -30 "$LOGDIR/server.log" >&2; stop; exit 1
  fi
  if curl -sf "http://127.0.0.1:$PPORT/v1/models" 2>/dev/null | grep -q "\"$SERVED_NAME\""; then break; fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "startup timed out" >&2; stop; exit 1; fi
  sleep 10
done
grep -m1 "Applied TT_MODEL_CLASS_OVERRIDES" "$LOGDIR/server.log" || { echo "override not applied" >&2; stop; exit 1; }
if [ -n "$SNAP" ]; then
  grep -m1 "model code from $SNAPDIR/" "$LOGDIR/server.log" || { echo "snapshot not loaded" >&2; stop; exit 1; }
fi
echo "serving $SERVED_NAME at http://127.0.0.1:$PPORT (vLLM $VPORT); env $RUN_DIR/server.env"
