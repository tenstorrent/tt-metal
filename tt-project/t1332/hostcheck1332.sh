#!/bin/bash
# hostcheck1332.sh: CPU only, no device. The host check of task #1332's two-pass arms on old Eros's file (q7a), on the
# tree and build task #1315 rendered on (ltx-rt f08d45a1ebf1 copy, read only; task 1140's build), with the load switches
# of run1315.sh's q7a case plus the two-pass recipe's load key. Writes nothing into another task's folder.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=/home/smarton/fasth3/data/t1315/tree-f08d45a1ebf1; B=$P/worktrees/t1140-land
[ "$(cat $W/COMMIT 2>/dev/null)" = f08d45a1ebf12d3838515acd790ec42a60e6e1cf ] || { echo "HOSTCHECK_INPUT no tree copy at $W"; exit 3; }
T=$(mktemp -d /tmp/hostcheck1332.XXXXXX) || exit 3
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$T HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/jit
for k in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_)[A-Z0-9_]*'); do unset $k; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_SOL_ATTN=0 H3_TRANSFORMER_FILE=/home/sulphur/models/q7/q7a.safetensors
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
[ -r "$H3_TRANSFORMER_FILE" ] && [ -r "$MINIMAX_H3_LOWRES_UPSCALER" ] || { echo "HOSTCHECK_INPUT a weight file is missing"; exit 3; }
cd $T && python -u $P/t1332/hostcheck1332.py; rc=$?
cd /; rm -rf $T; exit $rc
