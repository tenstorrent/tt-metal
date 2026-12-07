#!/bin/bash
# task 1420 wait probe (read-only, model-free, under a minute; run from the project root as
#   /home/smarton/fasth3/tt-metal/tt-project/t1420/probe1420.sh || exit 1 ).
# Since run 5165 the renders run on two Beanfield boxes (yyz2-d35u02 seeds 44 and 43, yyz2-d30u08 seed 42; yyz2-d26u08
# was left at 03:34 PST 12-07), each watched from blx04 by bean/watch1420.sh (detached jobs beanw3-s44 of run 5165,
# beanw-s42 and beanw-s43 of run 5153), which fetches the frames and runs
# post1420.sh. A name in tt-project/t1420/pieces.seen (one per line, written by the run that read it) no longer wakes.
# Exit 0, with the reason on one line, once one of these holds:
#   - a watcher ended badly or is gone without its end (remote job without DONE, frames not fetched, post failed);
#   - seed 44's or seed 42's rows are ready (post-<box>-s<seed>/DONE; seed 42 runs alone on its box and ends about two
#     hours before the paired seeds 43 and 44); or two seeds' rows are ready; or rows are ready and no watcher runs;
#   - the blx04 render of seed 44 is done, or ended without DONE and not by the hand-over (no blx04-s44-ended marker).
# Exit 1 with one constant line until then.
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420; D=/home/smarton/fasth3/data/t1420; RUN=$R/tt-project/state/runs/5153
TTP=$R/tt-project/harness/bin/ttp; O=$D/ref-s44
seen() { grep -qx "$1" $E/pieces.seen 2> /dev/null; }
ready=""; nready=0; pending=0; failed=""
for p in "yyz2-d35u02 44 5165/beanw3-s44" "yyz2-d30u08 42 5153/beanw-s42" "yyz2-d35u02 43 5153/beanw-s43"; do
  set -- $p
  if [ -e $D/post-$1-s$2/DONE ]; then seen post-$1-s$2 || { ready="$ready s$2"; nready=$((nready + 1)); }; continue; fi
  seen fail-$1-s$2 && continue
  timeout 20 $TTP detach --check $R/tt-project/state/runs/$3.rc > /dev/null 2>&1
  case $? in 1) pending=$((pending + 1)) ;; *) failed="$failed s$2 on $1 (fail-$1-s$2)" ;; esac
done
[ -n "$failed" ] && { echo "t1420 probe: wake: a watcher ended without rows:$failed (read data/t1420/bean-<box>-s<seed>.log)"; exit 0; }
case "$ready" in *s44*|*s42*) echo "t1420 probe: wake: rows ready:$ready (read them, RULE-1420.txt)"; exit 0 ;; esac
{ [ $nready -ge 2 ] || { [ $nready -ge 1 ] && [ $pending = 0 ]; }; } && { echo "t1420 probe: wake: rows ready:$ready (read them, RULE-1420.txt)"; exit 0; }
if [ ! -e $D/blx04-s44-ended ] && ! seen blx04-s44; then
  [ -e $O/DONE ] && { echo "t1420 probe: wake: the blx04 render of seed 44 is done (read the rows)"; exit 0; }
  rc=$R/tt-project/state/runs/5119/chain1420c.rc
  [ -e $rc ] && { echo "t1420 probe: wake: the blx04 chain chain1420c ended (rc $(head -c 20 $rc | tr -d '\n')) without DONE"; exit 0; }
  pid=$(head -1 $O/pid 2> /dev/null)
  [ -n "$pid" ] && [ ! -d /proc/$pid ] && { echo "t1420 probe: wake: the blx04 render process $pid is gone without DONE"; exit 0; }
fi
echo "t1420 probe: waiting: the CPU renders of seeds 44, 42 and 43 run on the Beanfield boxes"; exit 1
