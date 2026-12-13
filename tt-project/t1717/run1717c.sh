#!/bin/bash
# Task 1717 cut-3 pair: run1717.sh with the serving project's rung rule on top of the tree's ladder (T1707_SERVE=1)
# and, on a tree whose warmup takes `rungs`, the two served rungs bound right after the load (T1717_WARM; the tree
# without the argument writes a warm_rungs row that says it ran nothing). Same arguments and exit codes as run1717.sh.
# An arm named `after` must be the land head, checked here in the job (job 624's after arm was an older head from a
# stale spec file): its label, the tree's COMMIT and the changed files by sha256; exit 3 otherwise.
LAND=347da6f53d63; Q=/home/smarton/fasth3/data/t1717
for a in "$@"; do
  case $a in
  after:$LAND)
    HC=$(cut -c1-12 $Q/tree-$LAND/COMMIT 2> /dev/null)
    if [ "$HC" != $LAND ] || ! (cd $Q/tree-$LAND && sha256sum -c --quiet $Q/job/land-$LAND.sha256) > /dev/null 2>&1; then
      echo "T1717_INPUT tree-$LAND is not the land head (its COMMIT says '$HC', or a file differs from land-$LAND.sha256)"; exit 3
    fi
    echo "T1717 LANDHEAD after arm: tree-$LAND, COMMIT $HC, pipeline_minimax_h3.py sha256 $(sha256sum $Q/tree-$LAND/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-16), files as land-$LAND.sha256" ;;
  after:*) echo "T1717_INPUT the after arm is $a, not the land head $LAND"; exit 3 ;;
  esac
done
export T1707_SERVE=1 T1717_WARM=${T1717_WARM:-77824:anc,79872:a5}
exec bash /home/smarton/fasth3/data/t1717/job/run1717.sh "$@"
