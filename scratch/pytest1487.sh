#!/bin/bash
# usage: t1487-pytest.sh <tree> <pytest args...>; runs CPU tests of <tree> against the t1140-land build
W=$1; shift
cd "$W" && TT_METAL_HOME=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land PYTHONPATH=$W:/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land/ttnn:/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land/tools LD_LIBRARY_PATH=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land/build_Release/lib exec /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider "$@"
