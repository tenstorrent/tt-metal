#!/bin/bash
# cputest1115.sh <tree> <pytest args...>: CPU tests of a Python tree against task #889's build of ltx-rt (no device).
set -eo pipefail
W=$(readlink -f "$1"); shift
B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t889
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TTP_NO_DEVICE=1
cd "$W"
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -c "$W/pytest.ini" --rootdir="$W" -q -p no:cacheprovider "$@"
