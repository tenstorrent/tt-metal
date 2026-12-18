#!/bin/bash
# run2083.sh <args of proto2083.py>: the prototype against the tree's module, through fasth3-cpu
B=/home/smarton/fasth3/data/builds/eead2da1685c W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2083
cd /home/smarton/fasth3/tt-metal && TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib \
  tt-project/harness/bin/fasth3-cpu python_env/bin/python $W/scratch/${PY:-proto2083.py} "$@"
