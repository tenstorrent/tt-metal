#!/bin/bash
# t960 host tests: worktree python, t772's built ttnn. usage: t960-hosttest.sh <tree> <pytest args...>
W=$1; shift; B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t889
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1
cd $W && exec python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider "$@"
