#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Starts the transcription server: `vllm serve --omni` with the Tenstorrent
# plugin (vllm-tt-plugin), serving Cohere Transcribe 2 through
# ct2/generator_vllm.py on one Blackhole device.
#
# usage: serve.sh --port N --weights DIR      (DIR: the checkpoint, with config.json)
#
# Environment:
#   TT_METAL_HOME          the tt-metal checkout (default: the tree this script is in)
#   PYTHON_ENV_DIR         its Python environment, with vLLM, vLLM-Omni and the
#                          plugin installed (default: $TT_METAL_HOME/python_env)
#   TT_CACHE_PATH          optional: compiled kernels are kept in $TT_CACHE_PATH/kernels
#   MESH_DEVICE            default P150 (one Blackhole device)
#   CT2_SERVED_MODEL_NAME  default CohereLabs/cohere-transcribe-2.0-nano
# deploy/serve.env holds more environment settings of the server and
# deploy/tt_cohere_asr_v2.yaml its vLLM-Omni deploy config.
#
# The server is ready once GET /health returns 200; vLLM's own numbers are at
# GET /metrics.
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
TT_METAL="${TT_METAL_HOME:-$(cd "$SRC/../../../.." && pwd)}"
SERVED="${CT2_SERVED_MODEL_NAME:-CohereLabs/cohere-transcribe-2.0-nano}"
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --weights) WEIGHTS="$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "$PORT" ] && [ -f "$WEIGHTS/config.json" ] \
  || { echo "usage: serve.sh --port N --weights DIR (with config.json)" >&2; exit 2; }
WEIGHTS="$(cd "$WEIGHTS" && pwd)"

RUN_DIR="" SERVER="" SENTINEL="" READY="" FORWARDED=""
cleanup() {
  for p in "$READY" "$SENTINEL"; do
    if [ -n "$p" ]; then kill "$p" 2>/dev/null; wait "$p" 2>/dev/null; fi
  done
  [ -z "$RUN_DIR" ] || rm -rf "$RUN_DIR"
}
trap cleanup EXIT

# The server must see each stop signal exactly once (a second SIGTERM would
# interrupt it while it closes the device). A signal sent to the whole process
# group (Ctrl-C in a terminal) reaches the server directly; one sent to this
# script alone is forwarded. The sentinel sits in the same process group with
# default signal handling and tells the two cases apart.
on_signal() {
  [ -n "$SERVER" ] || exit $((128 + $2))
  [ -z "$FORWARDED" ] || return 0
  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    kill -0 "$SENTINEL" 2>/dev/null || return 0
    sleep 0.05
  done
  FORWARDED=1
  kill -"$1" "$SERVER" 2>/dev/null || true
}
trap 'on_signal TERM 15' TERM
trap 'on_signal INT 2' INT

source "${PYTHON_ENV_DIR:-$TT_METAL/python_env}/bin/activate"

# deploy/serve.env first (one NAME=value per line), the settings below after it.
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ''|'#'*) continue ;; esac
  name="${line%%=*}"; value="${line#*=}"
  case "$name" in *[!A-Za-z0-9_]*) echo "serve.sh: deploy/serve.env: bad name $name" >&2; exit 2 ;; esac
  export "$name=$value"
done < "$SRC/deploy/serve.env"

# ct2 (the model and its vLLM class) is found through this directory on
# PYTHONPATH; the plugin is installed in the Python environment.
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$SRC:$TT_METAL" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MESH_DEVICE="${MESH_DEVICE:-P150}"
# Some host drivers cannot pin buffers that come from a file (tt-metal issues
# 55957, 63423): there, without this, a write of cached weights never returns.
export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0
[ -z "${TT_CACHE_PATH:-}" ] || export TT_METAL_CACHE="$TT_CACHE_PATH/kernels"
# A request is a whole recording; vLLM's default upload limit is 25 MB.
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=128
# No usage statistics from vLLM.
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

# tt-metal writes generated/ into the working directory, so run from a scratch
# directory (the source tree may be read-only).
RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ct2-vllm.XXXXXX")"
export TT_METAL_LOGS_PATH="$RUN_DIR/tt-metal-logs"
cd "$RUN_DIR"

( trap - INT; exec sleep 2147483647 ) &
SENTINEL=$!
( trap - INT; exec vllm serve "$WEIGHTS" --omni \
    --deploy-config "$SRC/deploy/tt_cohere_asr_v2.yaml" \
    --stage-init-timeout 1800 \
    --served-model-name "$SERVED" \
    --host 0.0.0.0 --port "$PORT" ) &
SERVER=$!

# Say so once the API answers: vLLM's /health is 200 only after every stage's
# engine has loaded its model.
( trap - INT
  while kill -0 "$SERVER" 2>/dev/null; do
    if curl -fsS -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null; then echo "serve.sh: ready on port $PORT"; exit 0; fi
    sleep 1
  done ) &
READY=$!

set +e
while :; do
  wait "$SERVER"; STATUS=$?
  kill -0 "$SERVER" 2>/dev/null || break
done
wait "$SERVER" 2>/dev/null; AGAIN=$?
[ "$AGAIN" -eq 127 ] || STATUS=$AGAIN
exit "$STATUS"
