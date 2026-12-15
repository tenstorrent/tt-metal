#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Start the transcription server: the model is loaded once onto one Blackhole processor (CT2_MESH, default 1x1).
# usage: serve_card.sh --port N --weights DIR        (or env PORT / MODEL_DIR)
# Runs in the built tt-metal tree's Python environment ($TT_METAL_HOME/python_env); TT_METAL_HOME defaults to
# the root of the tt-metal checkout that contains this script.
set -e
TT_METAL="${TT_METAL_HOME:-$(cd "$(dirname "$0")/../../../../.." && pwd)}"
PORT="${PORT:-8000}"; WEIGHTS="${MODEL_DIR:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --weights) WEIGHTS="$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -f "$WEIGHTS/config.json" ] || { echo "usage: serve_card.sh --port N --weights DIR (with config.json)" >&2; exit 2; }
SRC="$(cd "$(dirname "$0")/.." && pwd)"
source "$TT_METAL/python_env/bin/activate"
export TT_METAL_HOME="$TT_METAL" PYTHONPATH="$TT_METAL:$SRC" HF_HUB_OFFLINE=1 TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0
[ -z "${TT_CACHE_PATH:-}" ] || export TT_METAL_CACHE="$TT_CACHE_PATH/kernels"
RUN_DIR="${CT2_RUN_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/ct2-serve.XXXXXX")}"
cd "$RUN_DIR"   # tt-metal writes generated/ into the working directory
exec python "$SRC/server/card_server.py" --port "$PORT" --weights "$WEIGHTS"
