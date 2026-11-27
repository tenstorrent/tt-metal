#!/bin/bash
# t790 CPU tests (no device): the H3 adapter loader, the Turbo schedule hooks and the scheduler.
# ttnn and the build come from BUILD_TREE (default: t764's build, same kernel level as ltx-rt f5a3c0431f34),
# models from W (default: the t790 worktree; W=<other tree> runs the same tests on a base checkout).
set -u
ROOT=/home/smarton/fasth3/tt-metal
W=${W:-$ROOT/tt-project/worktrees/t790}
B=${BUILD_TREE:-$ROOT/tt-project/worktrees/t764}
source $ROOT/python_env/bin/activate
export TT_METAL_HOME=$B LD_LIBRARY_PATH=$B/build_Release/lib PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1
export TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE=1
cd $W
T=models/tt_dit/tests
exec python3 -m pytest --rootdir=. --confcutdir=. -p no:cacheprovider -q \
  $T/models/minimax_h3/test_h3_adapter_loader_minimax_h3.py $T/unit/test_minimax_h3_hyperflow.py \
  $T/models/minimax_h3/test_scheduler_minimax_h3.py "$@"
