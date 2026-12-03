#!/bin/bash
# leafcheck.sh <out.jsonl> <leaf dir> <base leaf dir> <adapter file> [limit]: leafcheck.py in the ltx-rt tip's
# Python tree (task 1194's copy, b6a77fd244e6: its Turbo pipeline and adapter loader equal origin/ltx-rt
# 51a4e808fa4c) with task 1140's built libraries. CPU only: TT_VISIBLE_DEVICES stays empty, no device is opened.
P=/home/smarton/fasth3/tt-metal/tt-project; B=$P/worktrees/t1140-land; W=/home/smarton/fasth3/data/t1194/tree-b6a77fd244e6
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
cd /home/smarton/fasth3/data/t1203/tmp || exit 3
exec python -u $P/t1203/leafcheck.py --tree $W --leaf "$2" --base-leaf "$3" --ckpt ${CKPT:-/home/smarton/models/minimax-h3/transformer} \
  --adapter "$4" --out "$1" --limit "${5:-0}" --other-leaf "${OTHER:-}"
