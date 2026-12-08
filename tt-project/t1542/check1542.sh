#!/bin/bash
# check1542.sh [N,N,...]: on blx04, CPU only (run it through tt-project/harness/bin/fasth3-cpu), no model and no
# device: our tree's layout and noise (tree1542.py, tree bb3645e89ac9) against what ref1542.py feeds the authors' code.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1542; O=/home/smarton/fasth3/data/t1542/layout
B=$R/tt-project/worktrees/t1140-land; W=/home/smarton/fasth3/data/t1524/tree-bb3645e89ac9
N=${1:-272,2288}
mkdir -p "$O"
( source $R/python_env/bin/activate
  export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_VISIBLE_DEVICES=
  python $T/tree1542.py "$O" "$N" ) | tail -1 | cut -c1-600
PYTHONDONTWRITEBYTECODE=1 /home/smarton/fasth3/data/t1124/venv-ref/bin/python $T/check1542.py "$O" "$N" \
  /home/smarton/fasth3/data/t1524/lxr-fl/arm.json | tail -1 | cut -c1-900
