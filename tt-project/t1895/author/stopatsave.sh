#!/bin/bash
# stopatsave.sh FOLDER [now] (on a render box, order 6367): ends our render that writes to $T/FOLDER right after its
# next save (a block state's .sha256 or a forward file), by its own process group (pid file, owner and command line
# checked), so no more than seconds of a block are lost. Waits at most 20 min for that save. With `now`: at once
# (for a render whose work is not wanted). Touches nothing else.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-t1895; F=$1; O=$T/$F
P=$(cat $O/pid 2>/dev/null)
mine() {
  [ -n "$P" ] && [ -r /proc/$P/cmdline ] && [ "$(stat -c %u /proc/$P 2>/dev/null)" = "$(id -u)" ] &&
    tr '\0' ' ' < /proc/$P/cmdline | grep -q "ref1517.py flash .*--out $O "
}
mine || { echo "STOP: no render of ours writes to $O (pid file: $P)"; exit 3; }
G=$(ps -o pgid= -p $P | tr -d ' ')
[ -n "$G" ] && [ "$G" != "$(ps -o pgid= -p $$ | tr -d ' ')" ] || { echo "STOP: process group of $P not usable ($G)"; exit 3; }
last() { ls -t $O/blockstate-f*-b??.pt.sha256 $O/forward??.pt 2>/dev/null | head -1; }
L=$(last); n=0
while [ "${2:-}" != now ] && [ "$(last)" = "$L" ]; do
  n=$((n + 1)); [ $n -gt 600 ] && { echo "STOP: no new save in 20 min, nothing ended"; exit 6; }
  mine || { echo "the render ended by itself"; exit 4; }
  sleep 2
done
N=$(last); [ "${2:-}" = now ] || sleep 1
kill -TERM -- -$G
for i in $(seq 40); do mine || break; sleep 1; done
mine && { kill -KILL -- -$G; sleep 3; }
mine && { echo "STOP: pid $P still runs"; exit 7; }
echo "$(date -u +%FT%TZ) ended $F (pid $P, group $G) after the save of $(basename $N)"
