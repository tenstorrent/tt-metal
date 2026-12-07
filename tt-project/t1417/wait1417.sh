#!/bin/bash
# task 1417 wait probe (read-only, run from the project root, under a minute). Exit 0 when:
# - a clip's rows' inputs are ready or given up: /home/smarton/fasth3/data/t1417/post/<NAME>/DONE or GIVEUP with NAME not yet
#   in $D/post.seen (bfpost1417.sh makes them after a box's DONE row: the encode there, the copy back, post1417.sh);
# - a Beanfield box has a result row not yet read (results.txt there; NOISE, DONE and RATE rows are not counted: FAILED,
#   YIELD; $D/bf.seen, not tracked, holds "<ssh alias> <rows read>");
# - a driver there no longer runs and the box's last row is not DONE (after a DONE the watcher's marker is the wake);
# - the watcher's detached job has ended (the file named in bfpost.rcpath exists);
# - the project's machine list no longer names yyz2-c28u02; or bf.deadline (epoch) has passed.
# Else one constant line and exit 1. A box that does not answer counts as not yet.
R=/home/smarton/fasth3/tt-metal; H=$R/tt-project/t1417; D=/home/smarton/fasth3/data/t1417
for m in $D/post/*/DONE $D/post/*/GIVEUP; do
  [ -e "$m" ] || continue
  n=${m%/*}; n=${n##*/}
  case "$n" in _*) continue ;; esac
  grep -qx "$n" $D/post.seen 2> /dev/null || { echo "t1417: ${m##*/} for $n"; exit 0; }
done
al=$(timeout 10 $R/tt-project/harness/bin/ttp config FastH3 machines.allowed 2> /dev/null < /dev/null)
if [ -n "$al" ] && ! echo "$al" | grep -q yyz2-c28u02; then echo "t1417: machines.allowed no longer names yyz2-c28u02"; exit 0; fi
while read -r box seen; do
  [ -n "${box:-}" ] || continue
  out=$(timeout 12 ssh -o BatchMode=yes -o ConnectTimeout=8 "$box" 'B=/home/smarton/fasth3-ref1417; n=$(grep -vc " NOISE \| DONE \| RATE " $B/results.txt 2>/dev/null); l=$(tail -n 1 $B/results.txt 2>/dev/null | cut -d" " -f2); p=$(cat $B/job/driver.pid 2>/dev/null); if [ -n "$p" ] && grep -qa bf1417 /proc/$p/cmdline 2>/dev/null; then a=alive; else a=gone; fi; echo "${n:-0} $a ${l:--}"' 2> /dev/null < /dev/null) || continue
  set -- $out
  [ "${1:-0}" -gt "$seen" ] 2> /dev/null && { echo "t1417: $box has result row $1 (read: $seen)"; exit 0; }
  [ "${2:-}" = gone ] && [ "${3:-}" != DONE ] && { echo "t1417: the render driver on $box is not running"; exit 0; }
done < $D/bf.seen
rc=$(cat $H/bfpost.rcpath 2> /dev/null)
[ -n "$rc" ] && [ -e "$rc" ] && { echo "t1417: the watcher bfpost1417 has ended"; exit 0; }
[ "$(date +%s)" -ge "$(cat $H/bf.deadline 2> /dev/null || echo 0)" ] && { echo "t1417: the time set for the next look has come"; exit 0; }
echo "t1417: the Beanfield renders run; no new result row"; exit 1
