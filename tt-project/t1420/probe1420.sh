#!/bin/bash
# task 1420 wait probe (read-only, model-free, under a minute; run from the project root as
#   /home/smarton/fasth3/tt-metal/tt-project/t1420/probe1420.sh || exit 1 ).
# The CPU renders run on two Beanfield boxes: seed 42 on yyz2-d30u08 (watcher beanw-s42 of run 5153), seed 43 on
# yyz2-d35u02 (beanw-s43 of run 5153), seed 44 on yyz2-d35u02 (beanw3-s44 of run 5165) until bean/move1420.sh (detached
# job move-s44 of run 5180) moves it to yyz2-d30u08 at seed 42's last forward and becomes its watcher there. A watcher
# fetches the frames to blx04 and runs post1420.sh. A name in tt-project/t1420/pieces.seen (one per line, written by the
# run that read it) no longer wakes: post-<box>-s<seed>, fail-<job name>, stuck-move-s44.
# Exit 0, with the reason on one line, once one of these holds:
#   - a finished clip's rows are ready (post-<box>-s<seed>/DONE), each seed once; not on single forwards;
#   - a watcher or the mover ended without rows (remote job without DONE, frames not fetched, post failed, no move);
#   - the move was triggered and is not done 30 minutes later.
# Exit 1 with one constant line until then.
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420; D=/home/smarton/fasth3/data/t1420; RUNS=$R/tt-project/state/runs
TTP=$R/tt-project/harness/bin/ttp; M=$D/move-s44
seen() { grep -qx "$1" $E/pieces.seen 2> /dev/null; }
if seen fail-move-s44 || [ ! -e $RUNS/5180/move-s44.started ]; then w44=5165/beanw3-s44; else w44=5180/move-s44; fi
ready=""; failed=""
for p in "44 $w44" "42 5153/beanw-s42" "43 5153/beanw-s43"; do
  set -- $p; got=0
  for a in yyz2-d30u08 yyz2-d35u02; do
    [ -e $D/post-$a-s$1/DONE ] && { got=1; seen post-$a-s$1 || ready="$ready s$1 (post-$a-s$1)"; }
  done
  [ $got = 1 ] && continue
  seen fail-${2#*/} && continue
  timeout 20 $TTP detach --check $RUNS/$2.rc > /dev/null 2>&1
  case $? in 1) ;; *) failed="$failed s$1 (job $2, piece fail-${2#*/})" ;; esac
done
[ -n "$failed" ] && { echo "t1420 probe: wake: a job ended without rows:$failed (read data/t1420/bean-<box>-s<seed>.log or move-s44.log)"; exit 0; }
[ -n "$ready" ] && { echo "t1420 probe: wake: rows ready:$ready (read them, RULE-1420.txt)"; exit 0; }
if [ -e $M/trigger ] && [ ! -e $M/moved ] && ! seen stuck-move-s44; then
  [ $(( $(date +%s) - $(head -n 1 $M/trigger) )) -gt 1800 ] && { echo "t1420 probe: wake: the move of seed 44 was triggered over 30 min ago and is not done (data/t1420/move-s44.log)"; exit 0; }
fi
echo "t1420 probe: waiting: the CPU renders of seeds 44, 42 and 43 run on the Beanfield boxes"; exit 1
