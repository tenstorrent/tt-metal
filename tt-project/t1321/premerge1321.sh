#!/bin/bash
# premerge1321.sh: task 1321, CPU only. Base H3 + adapter v1.2 merged on the host (premerge1321.py) into
# /home/smarton/fasth3/data/t1321/merged-v12 (about 65 G), with the tree and libraries of run1321.sh; through
# fasth3-cpu (4 threads, nice 19, CPUs 16-23). No device is opened.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1321; D=$P/t1321
B=$P/worktrees/t1140-land; W=$R/tree-1f60777b73a1; O=$R/merged-v12
[ ! -e $O/merged.json ] || { echo "PREMERGE already made: $O/merged.json"; exit 0; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 T1321_TREE=$(cat $W/COMMIT)
mkdir -p $R/tmp/premerge-home $O; export HOME=$R/tmp/premerge-home
cd $R/tmp || exit 3
exec $P/harness/bin/fasth3-cpu python -u -B $D/premerge1321.py \
  /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors $O
