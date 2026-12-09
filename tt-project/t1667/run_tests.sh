#!/bin/bash
# t1667: run pytest ids from a shipped tree on a spill host, CPU only, as checks/h3-host-tests.sh does.
# Call under the wrapper: fasth3-checks-wrap bash run_tests.sh <tree dir> <pytest args...>
set -u
cd "$1" || exit 2
shift
export FASTH3_TREE_COMPARISON="$PWD/ttnn/ttnn/comparison.py"
export PYTHONPATH="$PWD:$FASTH3_CHECKS:$FASTH3_CHECKS/subproc:$(dirname "$0")/plugins"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec "$FASTH3_CHECKS_PY" -m pytest -q -p no:cacheprovider --noconftest \
    -p fasth3_ltx_unit_fixtures -p fasth3_h3_device_stubs "$@"
