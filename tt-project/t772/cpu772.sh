#!/bin/bash
# t772 CPU tests (no device): the three named H3 host tests and the new Sol schedule test.
# ttnn and the build come from BUILD_TREE (default: this task's own worktree build), models from SRC_TREE (default: the t772 worktree).
set -u
ROOT=/home/smarton/fasth3/tt-metal
W=${SRC_TREE:-$ROOT/tt-project/worktrees/t772}
B=${BUILD_TREE:-$W}
source $ROOT/python_env/bin/activate
export TT_METAL_HOME=$B LD_LIBRARY_PATH=$B/build_Release/lib PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1
export TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE=1
cd $W
T=models/tt_dit/tests/models/minimax_h3
exec python3 -m pytest --rootdir=. --confcutdir=. -p no:cacheprovider -q \
  $T/test_policy_minimax_h3.py $T/test_scheduler_minimax_h3.py $T/test_length_classes_minimax_h3.py \
  $T/test_sol_schedule_minimax_h3.py "$@"
