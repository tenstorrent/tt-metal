#!/bin/bash
# Run pytest ids of this worktree (or of the tree given as W=) against the shared build, on blx04's CPU lane.
W=${W:-/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1716}
B=/home/smarton/fasth3/data/builds/a29b7b89691c
cd "$W" || exit 2
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider "$@"
