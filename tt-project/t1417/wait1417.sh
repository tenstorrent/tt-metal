#!/bin/bash
# task 1417 wait probe (read-only, run from the project root, under a minute). Exit 0 when a Beanfield box has a result row
# not yet read (results.txt there, NOISE rows not counted: RATE, FAILED, DONE; bf.seen holds "<ssh alias> <rows read>"), when a driver there
# no longer runs, when the project's machine list no longer names yyz2-c28u02, or when bf.deadline (epoch) has passed; else
# one constant line and exit 1. A box that does not answer counts as not yet.
R=/home/smarton/fasth3/tt-metal; H=$R/tt-project/t1417
al=$(timeout 10 $R/tt-project/harness/bin/ttp config FastH3 machines.allowed 2> /dev/null < /dev/null)
if [ -n "$al" ] && ! echo "$al" | grep -q yyz2-c28u02; then echo "t1417: machines.allowed no longer names yyz2-c28u02"; exit 0; fi
while read -r box seen; do
  [ -n "${box:-}" ] || continue
  out=$(timeout 12 ssh -o BatchMode=yes -o ConnectTimeout=8 "$box" 'B=/home/smarton/fasth3-ref1417; n=$(grep -vc " NOISE " $B/results.txt 2>/dev/null); p=$(cat $B/job/driver.pid 2>/dev/null); if [ -n "$p" ] && grep -qa bf1417 /proc/$p/cmdline 2>/dev/null; then a=alive; else a=gone; fi; echo "${n:-0} $a"' 2> /dev/null < /dev/null) || continue
  set -- $out
  [ "${1:-0}" -gt "$seen" ] 2> /dev/null && { echo "t1417: $box has result row $1 (read: $seen)"; exit 0; }
  [ "${2:-}" = gone ] && { echo "t1417: the render driver on $box is not running"; exit 0; }
done < $H/bf.seen
[ "$(date +%s)" -ge "$(cat $H/bf.deadline 2> /dev/null || echo 0)" ] && { echo "t1417: the time set for the next look has come"; exit 0; }
echo "t1417: the Beanfield renders run; no new result row"; exit 1
