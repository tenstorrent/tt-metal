#!/bin/bash
# wait1473.sh <stage>: model-free wake check of task #1473, read-only, run from anywhere.
#   stage 1: passes once the sparse chain has timed its 10 s cells, or once any chain has ended.
#   stage 2: passes once both chains have ended.
#   stage 3: passes once both chains have ended, or one has ended with a failure, or task 1467's note
#            `ROWS lane beanfield broker` (the job line for yyz2-d35u08) shows in a run's progress file and this
#            task has not taken it yet (bean.taken in this folder).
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
  3)
    if [ -e $D/s.done ] && [ -e $D/d.done ]; then
      echo "task 1473: both chains ended: s.done=$(cat $D/s.done) d.done=$(cat $D/d.done)"
      exit 0
    fi
    for c in s d; do
      if [ -e $D/$c.done ] && [ "$(cat $D/$c.done)" != 0 ]; then
        echo "task 1473: chain $c ended with $(cat $D/$c.done): $(tail -n 1 $D/$c.results 2>/dev/null | cut -c1-200)"
        exit 0
      fi
    done
    for c in s d; do  # a driver that died without its end marker (kill -9, out of memory): wake and restart it
      p=$(cat $D/$c.pid 2>/dev/null)
      if [ ! -e $D/$c.done ] && ! tr '\0' ' ' < /proc/${p:-0}/cmdline 2>/dev/null | grep -q "chain1473.sh $c "; then
        echo "task 1473: the driver of chain $c is gone without an end marker: start it again (NOTES.md)"
        exit 0
      fi
    done
    if [ ! -e $D/bean.taken ]; then
      f=$(grep -lsF 'PST ROWS lane beanfield broker' $D/../state/runs/5[3-9]??/progress.md 2>/dev/null | tail -n 1)
      if [ -n "$f" ]; then
        echo "task 1473: task 1467's job line for yyz2-d35u08 is posted ($f): the 10 s cells run there once more"
        exit 0
      fi
    fi
    echo "task 1473 waits on the blx04 broker: both chains (5 s and 15 s cells, sparse and dense arm) to end"
    exit 1 ;;
  *) echo "wait1473.sh: unknown stage $1"; exit 2 ;;
esac
