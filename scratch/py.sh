#!/bin/bash
# usage: scratch/py.sh <python args...>   (this tree's Python against build ee42344e8464, through fasth3-cpu)
W=$(cd "$(dirname "$0")/.." && pwd)
B=/home/smarton/fasth3/data/builds/ee42344e8464
here=/home/smarton/fasth3/tt-metal/tt-project/harness/checks
cd "$W" || exit 2
export TT_METAL_HOME=$B PYTHONPATH=$here:$here/subproc:$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib
export FASTH3_TREE_COMPARISON="$W/ttnn/ttnn/comparison.py"
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python "$@"
