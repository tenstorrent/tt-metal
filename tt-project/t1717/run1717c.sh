#!/bin/bash
# Task 1717 cut-3 pair: run1717.sh with the serving project's rung rule on top of the tree's ladder (T1707_SERVE=1)
# and, on a tree whose warmup takes `rungs`, the two served rungs bound right after the load (T1717_WARM; the tree
# without the argument writes a warm_rungs row that says it ran nothing). Same arguments and exit codes as run1717.sh.
export T1707_SERVE=1 T1717_WARM=${T1717_WARM:-77824:anc,79872:a5}
exec bash /home/smarton/fasth3/data/t1717/job/run1717.sh "$@"
