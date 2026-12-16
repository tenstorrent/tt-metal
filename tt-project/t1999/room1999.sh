#!/bin/bash
# Task 1999 retry_when probe (read-only, one ssh, under a minute; run from the project root).
# exit 0: the wait is over, for one of two reasons printed on the last line:
#   ROOM  /mnt/raid of yyz2-c21u08 has room for the ErosMax DiT cache leaf above the stop line
#         (205 GiB + 38.6 GiB leaf, plus 37.5 GiB when v1t.safetensors is no longer staged)
#   LOW   v1t.safetensors is staged and free space is under 203 GiB: the floor of 200 G
#         (message id 6345) is near, and the staged file (re-fetched in 210 s) has to go
#   ENDED task 2013 (the removal of done tasks' folders) has ended and the room is still not there
# exit 1: not yet (same line each time; the reading goes to $PROG). exit 255: ssh failed.
BOX=yyz2-c21u08
LANE=/mnt/raid/smarton/fasth3-c21u08
PROG=/home/smarton/fasth3/data/t1999/room.txt
GIB=1073741824
NEED=$((244 * GIB))        # 205 + 38.6, rounded up
V1T=$((38 * GIB))          # v1t.safetensors, 37.5 GiB, rounded up
LOW=$((203 * GIB))
WAITLINE="t1999: waiting for room on $BOX:/mnt/raid (ErosMax leaf 38.6 GiB above the 205 G stop line)"

out=$(timeout 50 ssh -o BatchMode=yes -o ConnectTimeout=30 "$BOX" \
  "df -B1 --output=avail /mnt/raid | tail -1; test -s $LANE/models/erosmax-v1/v1t.safetensors && echo have || echo none")
rc=$?
if [ "$rc" = 255 ]; then echo "$WAITLINE"; exit 255; fi
avail=$(printf '%s\n' "$out" | sed -n 1p | tr -d ' ')
v1t=$(printf '%s\n' "$out" | sed -n 2p)
case "$avail" in ''|*[!0-9]*) echo "$WAITLINE"; exit 1;; esac
[ "$v1t" = have ] || [ "$v1t" = none ] || { echo "$WAITLINE"; exit 1; }
mkdir -p "$(dirname "$PROG")" 2>/dev/null
echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M %Z') avail=$avail ($((avail / GIB)) GiB) v1t=$v1t" >> "$PROG" 2>/dev/null
need=$NEED
[ "$v1t" = none ] && need=$((NEED + V1T))
if [ "$avail" -ge "$need" ]; then echo "t1999: ROOM avail=$((avail / GIB)) GiB need=$((need / GIB)) GiB v1t=$v1t"; exit 0; fi
if [ "$v1t" = have ] && [ "$avail" -lt "$LOW" ]; then echo "t1999: LOW avail=$((avail / GIB)) GiB, under 203 GiB with v1t staged"; exit 0; fi
# the removal is task 2013's (coordinator, 13:40 PST 12-16): once it has ended without ROOM, the wait is over too
st=$(timeout 20 ttp task FastH3 show 2013 2>/dev/null | grep -o -m1 'status: [a-z_]*' | cut -d' ' -f2)
case "$st" in done|failed|blocked|cancelled|dropped)
  echo "t1999: ENDED task 2013 is $st, avail=$((avail / GIB)) GiB under need=$((need / GIB)) GiB v1t=$v1t"; exit 0;;
esac
echo "$WAITLINE"
exit 1
