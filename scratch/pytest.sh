#!/bin/bash
# usage: t1823-pytest.sh <worktree> <pytest args...>
W=$1; shift
B=/home/smarton/fasth3/data/builds/8d539c557bd1
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib TTP_NO_DEVICE=1
cd "$W" && exec /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --confcutdir=. -p no:cacheprovider "$@"
