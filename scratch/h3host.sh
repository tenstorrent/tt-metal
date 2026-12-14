#!/bin/bash
# usage: h3host.sh <worktree> <pytest args...>   (the check's own environment, see harness/checks/h3-host-tests.sh)
W=$1; shift
here=/home/smarton/fasth3/tt-metal/tt-project/harness/checks
cd "$W" || exit 2
export FASTH3_TREE_COMPARISON="$PWD/ttnn/ttnn/comparison.py" PYTHONPATH="$here:$here/subproc" OMP_NUM_THREADS=1 TTP_NO_DEVICE=1
exec /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -q -p no:cacheprovider --noconftest -p fasth3_ltx_unit_fixtures -p fasth3_h3_device_stubs "$@"
