#!/bin/bash
# CPU tests of this worktree against the shared build of its key.
W=${W:-/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1847}
B=/home/smarton/fasth3/data/builds/7521c0d87053
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib
cd "$W" && exec /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -q -p no:cacheprovider "$@"
