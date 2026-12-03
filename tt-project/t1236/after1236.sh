#!/bin/bash
# after1236.sh <label> <chain>: the mechanical steps after a chain of task #1236, with no model run. It waits for the
# chain's end file (tt-project/t1236/<chain>.done), runs the CPU post step (post1236.sh through fasth3-cpu), then
# scores the timed pair with VBench through fasth3-score (the three fast dimensions first; with a third argument
# `ms` also motion_smoothness). Each finished unit appends one line to tt-project/t1236/rows-<label>.txt, the file
# the hand-off's retry_when watches. Launch: ttp detach after1236e --idle-ok "..." -- bash after1236.sh v1t chain1236e ms
set -o pipefail
L=$1; N=$2; MS=${3:-}
case $L in v1t | v1tm025) ;; *) echo "bad label $L"; exit 2 ;; esac
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project/t1236; X=/home/smarton/fasth3/private/two-pass-erosmax
H=$G/tt-project/harness/bin; ROWS=$P/rows-$L.txt
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
row() { echo "$* $(now)" >> $ROWS; sync $ROWS 2>/dev/null; }
cnt() { local c; c=$(grep -c "$1" "$2" 2>/dev/null); echo ${c:-0}; }
n=0
while [ ! -e $P/$N.done ]; do
  pid=$(cat $P/$N.pid 2>/dev/null)
  if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
    sleep 10
    [ -e $P/$N.done ] || { echo "chain $N (pid $pid) is gone without an end file $(now)"; break; }
  fi
  n=$((n + 1)); [ $n -le 720 ] || { row "chain $N not ended after 6 h: nothing done"; exit 6; }
  sleep 30
done
echo "chain $N ended: $(cat $P/$N.done 2>/dev/null) $(now)"
$H/fasth3-cpu bash $P/post1236.sh $L > $P/post-$L.log 2>&1; rc=$?
row "post $L exit $rc: $(cnt . $X/rows/encode-$L.txt) clips exported; $(cnt '^PAIR1236' $X/rows/pair-$L.txt) pair lines; log tt-project/t1236/post-$L.log"
ttp progress report result --key "post-$L" "post step for $L exit $rc" > /dev/null 2>&1 || true
[ $rc = 0 ] || exit $rc
mkdir -p $X/rows/vbench
LIST=$P/vb-$L.list; : > $LIST
for a in eu 2p; do
  c=$X/clips/$L-ex4s-10-f8-$a-s44.mp4
  [ -s $c ] && echo "$c t1236-$L-$a-fast subject_consistency,background_consistency,imaging_quality $X/rows/vbench/$L-$a-fast.log" >> $LIST
done
if [ "$MS" = ms ]; then
  for a in eu 2p; do
    c=$X/clips/$L-ex4s-10-f8-$a-s44.mp4
    [ -s $c ] && echo "$c t1236-$L-$a-ms motion_smoothness $X/rows/vbench/$L-$a-ms.log" >> $LIST
  done
fi
[ -s $LIST ] || { row "vbench $L: no timed clip to score"; exit 0; }
$H/fasth3-score --list $LIST > $P/vb-$L.log 2>&1; vrc=$?
row "vbench $L exit $vrc: $(cat $X/rows/vbench/$L-*.log 2>/dev/null | grep -c '^VB ') of $(cnt . $LIST) rows scored; logs $X/rows/vbench/"
ttp progress report result --key "vbench-$L" "VBench rows for $L exit $vrc" > /dev/null 2>&1 || true
exit 0
