#!/bin/bash
# probe1466.sh <chain> [<chain> ...]: wait probe of task #1466 (read-only, seconds). Exit 0 once one of the named
# chains has ended and the post step of each of its jobs has written its rows (or 30 min have passed since its done
# file), once every job the chain ran has ended and the rows table is written after it (the crop decode of the post
# step is not waited for), or once a named chain's driver is gone and left no done file. Else one fixed line and
# exit 1; the line names what the chain waits on: its job on the blx04 broker, or the CPU step after the job.
# probe1466.sh --post <chain> ...: the same, but the CPU step is waited for whole (Addendum 13's verdict needs the
# decoded head shift of the post step): no pass on the rows table alone.
D=$(cd "$(dirname "$0")" && pwd)
POST=0; if [ "$1" = --post ]; then POST=1; shift; fi
ended() {
  local n=$1 ran posted
  [ -e "$D/$n.done" ] || return 1
  ran=$(sort -u "$D/$n.ran" 2>/dev/null | grep -c . || true)
  posted=$(grep -c '^post after job' "$D/$n.post.log" 2>/dev/null || true)
  [ "${posted:-0}" -ge "${ran:-0}" ] && return 0
  [ $(($(date +%s) - $(stat -c %Y "$D/$n.done"))) -ge 1800 ]
}
jobs_ended() {  # every job the chain submitted has its line in <chain>.results (the broker's end state, read by chain_job)
  local n=$1 ran res
  ran=$(sort -u "$D/$n.ran" 2>/dev/null | grep -c . || true)
  res=$(grep -c ' job=[0-9]* status=' "$D/$n.results" 2>/dev/null || true)
  [ "${ran:-0}" -ge 1 ] && [ "${res:-0}" -ge "${ran:-0}" ]
}
rows_written() {  # the compare's table is on disk and not older than the last job's result line
  [ -s "$D/forwards1466.txt" ] && [ -e "$D/$1.results" ] &&
    [ "$(stat -c %Y "$D/forwards1466.txt")" -ge "$(stat -c %Y "$D/$1.results")" ]
}
gone() {
  local n=$1 p
  [ -e "$D/$n.done" ] && return 1
  p=$(head -c 16 "$D/$n.pid" 2>/dev/null | tr -cd 0-9)
  [ -n "$p" ] && [ ! -d "/proc/$p" ]
}
for n in "$@"; do
  if ended "$n"; then echo "task 1466: chain $n ended ($(head -c 8 "$D/$n.done")), rows written"; exit 0; fi
  if gone "$n"; then echo "task 1466: the driver of chain $n is gone and left no done file"; exit 0; fi
  if [ $POST = 0 ] && jobs_ended "$n" && rows_written "$n"; then
    echo "task 1466: the jobs of chain $n ended and the rows table is written (crop decode not waited for)"; exit 0
  fi
done
for n in "$@"; do
  if jobs_ended "$n"; then echo "task 1466: waits for the CPU step after the jobs of chain $n (no job on the blx04 broker)"; exit 1; fi
done
echo "task 1466: waits for chain $* on the blx04 broker"
exit 1
