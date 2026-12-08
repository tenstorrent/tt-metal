#!/bin/bash
# probe1449.sh <chain> [<chain> ...]: wait probe of this task's chains (read-only, seconds). Exit 0 once one of the named
# chains (ja, jb, jc, jd) has ended and the post step of each of its jobs has written its rows (or 30 min have passed
# since its done file), or once a named chain's driver is gone and left no done file. Else one fixed line and exit 1.
D=$(cd "$(dirname "$0")" && pwd)
ended() {
  local n=$1 ran posted
  [ -e "$D/$n.done" ] || return 1
  ran=$(sort -u "$D/$n.ran" 2>/dev/null | grep -c . || true)
  posted=$(grep -c '^post after job' "$D/$n.post.log" 2>/dev/null || true)
  [ "${posted:-0}" -ge "${ran:-0}" ] && return 0
  [ $(($(date +%s) - $(stat -c %Y "$D/$n.done"))) -ge 1800 ]
}
gone() {
  local n=$1 p
  [ -e "$D/$n.done" ] && return 1
  p=$(head -c 16 "$D/$n.pid" 2>/dev/null | tr -cd 0-9)
  [ -n "$p" ] && [ ! -d "/proc/$p" ]
}
for n in "$@"; do
  if ended "$n"; then echo "task 1449: chain $n ended ($(head -c 8 "$D/$n.done")), rows written"; exit 0; fi
  if gone "$n"; then echo "task 1449: the driver of chain $n is gone and left no done file"; exit 0; fi
done
echo "task 1449: waits for chain $* on the blx04 broker"
exit 1
