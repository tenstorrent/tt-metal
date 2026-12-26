#!/bin/bash
# Start the Hy4.1-flash server and wait until it is healthy.
#   launch_server.sh [--fake | --fake-device] [--port N] [--max-model-len N] [--interleave P,D] [vLLM flags]
# default        the device model, inside tools/djob.sh: it holds the device queue until stop_server.sh
# --fake         the stand-in backend on the host; no board is opened
# --fake-device  the stand-in, but the plugin opens the real mesh (through djob.sh)
# Files: $HY41_SERVE_DIR (default work/serve/<port>): server.log, server.pid, stats.json
set -u
M=$(cd "$(dirname "$0")/.." && pwd); CK=$(cd "$M/../../.." && pwd); WORK=$(cd "$CK/.." && pwd)/work
MODE=device; PORT=8000; ARGS=()
while [ $# -gt 0 ]; do case $1 in
  --fake) MODE=fake; shift;; --fake-device) MODE=fake-device; shift;;
  --port) PORT=$2; shift 2;; *) ARGS+=("$1"); shift;; esac; done
export HF_HOME=${HF_HOME:-$CK/../hf}
SNAP=${HY41_SNAPSHOT:-$(ls -d "$HF_HOME"/hub/models--tencent--Hy4.1-flash/snapshots/* | head -1)}
DIR=${HY41_SERVE_DIR:-$WORK/serve/$PORT}; mkdir -p "$DIR"
if [ -f "$DIR/server.pid" ] && kill -0 "$(cat "$DIR/server.pid")" 2>/dev/null; then echo "already running, pid $(cat "$DIR/server.pid")"; exit 1; fi
if curl -s -o /dev/null "http://127.0.0.1:$PORT/health"; then echo "port $PORT is in use by another server"; exit 1; fi
rm -f "$DIR/server.pid" "$DIR/stats.json"; [ -f "$DIR/server.log" ] && mv "$DIR/server.log" "$DIR/server.prev.log"
# One torch thread in the server: with 8 on a shared host, the engine's small tensor ops wait on each other and every
# prefill/decode switch costs four times as much (serve/NOTES.md). A backend that needs threads to load weights sets its own.
export HY41_STATS_PATH=$DIR/stats.json OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
# A stopped chip becomes an error of the engine, and the server exits, instead of silence: seconds without progress of the dispatcher.
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-30}
[ $MODE != device ] && export HY41_BACKEND=models.autoports.tencent_hy4_1_flash.serve.fake_backend:FakeBackend
CMD=(python -m models.autoports.tencent_hy4_1_flash.serve.vllm_main --model "$SNAP" --port "$PORT" --pid-file "$DIR/server.pid" ${ARGS[@]+"${ARGS[@]}"})
cd "$CK" || exit 1
if [ $MODE = fake ]; then
  source python_env/bin/activate
  PYTHONPATH=$M/serve/host_ttnn:$CK setsid nohup "${CMD[@]}" >"$DIR/server.log" 2>&1 </dev/null &
  WAIT=${HY41_START_TIMEOUT:-300}
else
  # The server runs from a frozen copy of a commit (HY41_BUILD, default HEAD): edits in the working tree cannot reach it, not
  # even while it waits for the boards or compiles kernels.
  F=${M#$CK/}; BUILD=$(git rev-parse --short=11 "${HY41_BUILD:-HEAD}") || exit 1; SNAPDIR=$WORK/builds/$BUILD
  if [ ! -e "$SNAPDIR/.complete" ]; then
    rm -rf "$SNAPDIR"; mkdir -p "$SNAPDIR" && git archive "$BUILD" "$F" models/autoports/__init__.py | tar -x -C "$SNAPDIR" || exit 1
    sed -i "s#\"$F/tt/kernels/#\"#" "$SNAPDIR/$F"/tt/kernels/*  # includes by full path would come from the working tree
    ln -s "$CK/tt_metal" "$CK/tt_stl" "$SNAPDIR/"  # headers of tt-metal that tt/weights/wpack.py builds its converter from
    mkdir -p "$SNAPDIR/$F/tt/engram/build"; cp "$M/tt/engram/build/libengram.so" "$SNAPDIR/$F/tt/engram/build/"; touch "$SNAPDIR/$F/tt/engram/build/libengram.so" "$SNAPDIR/.complete"
  fi
  echo "build $BUILD from $SNAPDIR" | tee "$DIR/build.txt"
  CMD=(env PYTHONSAFEPATH=1 PYTHONPATH="$SNAPDIR:$CK" "${CMD[@]}")
  # djob.sh logs to work/logs; keep that log's path in server.log's place
  setsid nohup "$M/tools/djob.sh" -t "${HY41_SERVER_HOURS:-60}0000" -w 100000000 -n "serve$PORT" -- "${CMD[@]}" >"$DIR/djob.log" 2>&1 </dev/null &
  WAIT=${HY41_START_TIMEOUT:-3600}
fi
P=$!; echo $P >"$DIR/launcher.pid"
[ $MODE != fake ] && echo "queued behind other device jobs if there are any; see $DIR/djob.log"
for ((i = 0; i < WAIT; i++)); do
  if [ $MODE != fake ] && [ ! -e "$DIR/server.log" ]; then
    L=$(sed -n 's/^djob.* log \(.*\)$/\1/p' "$DIR/djob.log" | head -1); [ -n "$L" ] && ln -sfn "$L" "$DIR/server.log"; fi
  if curl -s -f -o /dev/null "http://127.0.0.1:$PORT/health"; then echo "healthy after ${i}s: http://127.0.0.1:$PORT/v1, log $DIR/server.log"; exit 0; fi
  if ! kill -0 $P 2>/dev/null; then echo "server exited"; tail -n 25 "$DIR/server.log" "$DIR/djob.log" 2>/dev/null | cut -c1-600; exit 1; fi
  sleep 1
done
echo "not healthy after ${WAIT}s; still running (log $DIR/server.log). Stop it with serve/stop_server.sh --port $PORT"; exit 2
