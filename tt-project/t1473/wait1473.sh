#!/bin/bash
# wait1473.sh <stage>: model-free wake check of task #1473, read-only, run from anywhere.
#   stage 1: passes once the sparse chain has timed its 10 s cells, or once any chain has ended.
#   stage 2: passes once both chains have ended.
# Exit 0: the wait is over (whatever the outcome). Exit 1: not yet, with the same line each time.
D=$(cd "$(dirname "$0")" && pwd)
case ${1:-1} in
  1)
    if [ -e $D/s.seg-10.done ] || [ -e $D/s.done ] || [ -e $D/d.done ]; then
      echo "task 1473: the first rows are ready (or a chain ended): s.done=$(cat $D/s.done 2>/dev/null || echo -) d.done=$(cat $D/d.done 2>/dev/null || echo -)"
      exit 0
    fi
    echo "task 1473 waits on the blx04 broker: the sparse chain's 10 s cells"
    exit 1 ;;
  2)
    if [ -e $D/s.done ] && [ -e $D/d.done ]; then
      echo "task 1473: both chains ended: s.done=$(cat $D/s.done) d.done=$(cat $D/d.done)"
      exit 0
    fi
    echo "task 1473 waits on the blx04 broker: both chains (sparse and dense arm) to end"
    exit 1 ;;
  *) echo "wait1473.sh: unknown stage $1"; exit 2 ;;
esac
