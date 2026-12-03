#!/bin/bash
# after1236f.sh: the mechanical step after the follow-up chain of task #1236 (chain1236f, label v1tf), with no model
# run. It waits for the chain's end file, runs the CPU post step (post1236f.sh through fasth3-cpu) and appends one
# line to tt-project/t1236/rows-v1tf.txt, the file the hand-off's retry_when watches.
# Launch: ttp detach after1236f --idle-ok "waits on the blx04 broker" -- bash after1236f.sh
set -o pipefail
L=v1tf; N=chain1236f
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
$H/fasth3-cpu bash $P/post1236f.sh > $P/post-$L.log 2>&1; rc=$?
row "post $L exit $rc: $(cnt . $X/rows/encode-$L.txt) clips exported; $(cnt '^CELL1236' $X/rows/table-$L.txt) cell lines; log tt-project/t1236/post-$L.log"
ttp progress report result --key "post-$L" "post step for $L exit $rc" > /dev/null 2>&1 || true
exit $rc
