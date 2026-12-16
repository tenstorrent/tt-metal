#!/bin/bash
# The five affected CPU test files on the land head (worktree t1972-land).
L=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1972-land; B=/home/smarton/fasth3/data/builds/91b739f8f40b
cd $L && TT_METAL_HOME=$B PYTHONPATH=$L:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib exec ttp clip -- \
  /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -q -n 3 -p no:cacheprovider \
  models/tt_dit/tests/models/minimax_h3/test_{decode_order,lowres_steps,trace_release,scheduler,policy}_minimax_h3.py
