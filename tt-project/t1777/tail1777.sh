#!/bin/bash
# tail1777.sh RUN_DIR: the one job the waiting hand-off waits on.
# Waits for the first detached post1777 to end (its rc file in RUN_DIR). While the finisher's last line is
# FIN_END rc=75 (the box's lock or route was busy), starts it again (at most 20 times, 120 s apart; it resumes by
# its <step>.done files), then eq1777.sh and post1777.sh again. Log: this job's own output.
# Exit 0: post ended rc 0. 1: a step failed. 75: still busy after 20 tries or 5 h.
set -u
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1777; D=/home/smarton/fasth3/data/stream-2p2
RUN=${1:?run dir}
cd $R || exit 1
say() { echo "[tail1777] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
last() { tail -n 1 "$1" 2> /dev/null | cut -c1-140; }
t0=$(date +%s)
until [ -e $RUN/post1777.rc ]; do
  [ $(( $(date +%s) - t0 )) -gt 19000 ] && { say "no post1777.rc after 5 h"; exit 75; }
  sleep 60
done
if last $D/post/post.log | grep -q 'POST_END rc=0'; then say "first pass: $(last $D/post/post.log)"; exit 0; fi
say "first pass ended: fin '$(last $D/fin/fin.log)' post '$(last $D/post/post.log)'"
i=0
while last $D/fin/fin.log | grep -q 'FIN_END rc=75'; do
  i=$((i + 1)); [ $i -gt 20 ] && { say "the finisher still ends 75 after 20 tries"; exit 75; }
  sleep 120
  say "finisher try $((i + 1))"
  $T/fin1777.sh > /dev/null 2>&1 &
  fp=$!
  sleep 15
  $T/eq1777.sh > /dev/null 2>&1; e=$?
  if [ $e = 75 ]; then wait $fp; say "try $((i + 1)): eq rc=75, fin '$(last $D/fin/fin.log)'"; continue; fi
  POST_WAIT=1 $T/post1777.sh > /dev/null 2>&1; p=$?
  wait $fp; f=$?
  say "try $((i + 1)): fin rc=$f eq rc=$e post rc=$p"
  [ $e = 0 ] && [ $p = 0 ] && exit 0
  exit 1
done
say "no redo: the finisher did not end 75"
exit 1
