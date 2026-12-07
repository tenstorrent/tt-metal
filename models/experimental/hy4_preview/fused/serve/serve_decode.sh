#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The decode-only OpenAI server (decode_server.py) on a model taken from a factory.
#
#   serve_decode.sh <model> [port] [decode_server.py arguments ...]
#
#   <model>   scripted                 canned replies, no arithmetic (loop / server / GPQA-runner proofs)
#             host                     the torch reference on the first layers of the checkpoint, CPU
#                                      (e.g. --model-arg layers=2 --model-arg rows=4)
#             device                   models.experimental.hy4_preview.fused.model.decode_model:DecodeModel.open
#                                      (use serve_board.sh for it: lock, quiet check, the board job's environment)
#             some.module:callable     any factory of an object with rows, max_positions, reset_row, step
#   port      default 18750
#
#   serve_decode.sh scripted 18750 --out $HY4_HOST_ROOT/hy4/serve_runs/scripted1
#   serve_decode.sh host 18751 --model-arg layers=2 --model-arg rows=4
#   HY4_DEVICE_OK=1 serve_decode.sh device 18750 --model-arg <key>=<value>
#
# "device" opens the Galaxy: this script takes no lock and checks nothing about the board, so it refuses to start
# that model unless HY4_DEVICE_OK=1 says the caller holds the board (PLAN.md 9). Everything else is CPU only.
# Env: TREE (the tt-metal tree to import from; default: the one this file is in), PY (the interpreter),
# HY4_HF_MODEL (tokenizer and chat template; the checkpoint for "host").
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -euo pipefail
[ $# -ge 1 ] || { sed -n '5,23p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
MODEL=$1
PORT=${2:-18750}
shift $(( $# >= 2 ? 2 : 1 ))
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=${TREE:-$(cd "$HERE/../../../../.." && pwd)}
PY=${PY:-$HY4_HOST_ROOT/hy4/tt-metal/python_env/bin/python}
if [ "$MODEL" = device ] && [ "${HY4_DEVICE_OK:-0}" != 1 ]; then
    echo "serve_decode.sh: the device model opens the Galaxy; set HY4_DEVICE_OK=1 once the board is yours" >&2
    exit 2
fi
export HY4_HF_MODEL=${HY4_HF_MODEL:-$HY4_HOST_ROOT/models/Hy4-preview}
export HY4_ROPE_PAIRING=${HY4_ROPE_PAIRING:-interleaved}
export PYTHONPATH=$TREE TOKENIZERS_PARALLELISM=false
cd "$TREE"
exec "$PY" -m models.experimental.hy4_preview.fused.serve.decode_server --port "$PORT" --model "$MODEL" "$@"
