#!/bin/bash
# cpuq1227.sh: task #1227's CPU work as one line in one fasth3-cpu place (one process at a time for the task):
# the anchored CPU reference (ref1227.sh anchored; it measures itself: postref1227.sh), then the plain one; before,
# between and after them the seconds of measuring for device clips a chain has kept since (post1227.sh, page1227.py),
# so a device arm does not wait for a place behind both references.
# Marks: /home/smarton/fasth3/data/t1227/ref/cpuq.after-anchored, cpuq.after-plain (epoch and the reference's exit code),
# cpuq.posted (device clips measured so far). Launch from the project root:
#   ttp detach --step none --results "../data/t1227/ref/ex4-*-s44/forward*.pt" --idle-ok "<why>" cpuq -- \
#     env WAIT_MEM=1 tt-project/harness/bin/fasth3-cpu bash tt-project/t1227/cpuq1227.sh
D=/home/smarton/fasth3/tt-metal/tt-project/t1227; R=/home/smarton/fasth3/data/t1227; X=/home/smarton/fasth3/private/lx-ref-dark
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
devpost() {  # device clips kept (record written) since the last measure
  local n; n=$(ls $R/out/lxd/lxd-*-s44.json 2>/dev/null | grep -c . || true)
  [ "$n" != "$(cat $R/ref/cpuq.posted 2>/dev/null || echo 6)" ] || return 0
  echo "cpuq1227 $(now): $n device clips kept, measuring"
  if bash $D/post1227.sh && $PY -I $D/page1227.py $X; then echo "$n" > $R/ref/cpuq.posted
  else echo "cpuq1227 $(now): the device measure failed (clips kept)" >&2; fi
}
mkdir -p $R/ref; rc=0
for w in anchored plain; do
  devpost
  r=0; bash $D/ref1227.sh $w || r=$?
  echo "cpuq1227 $(now): reference $w ended $r"
  devpost
  echo "$(date +%s) $r" > $R/ref/cpuq.after-$w
  [ $r = 0 ] || { rc=$r; break; }  # a failed or held reference is read before the next one starts
done
exit $rc
