#!/bin/bash
# Task 1508: the CPU post steps of the arms still open, folded into the wait. Runs detached (ttp detach postall1508).
# 1. ML3 and 2pL3 now (their clips are on disk).
# 2. waits for the chain round2 to end (its last job, 122; at most 90 min).
# 3. 2pLs3 and L4s if their clips were kept.
# Every CPU step inside post1508.sh goes through fasth3-cpu (one process, nice 19). No device, no scoring.
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1508
R=/home/smarton/fasth3/private/eros-adapters/round2
O=/home/smarton/fasth3/data/t1508/out
say() { echo "[postall] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
rc=0
say "post ML3 2pL3"
bash "$D/post1508.sh" ML3 2pL3 || { rc=$?; say "post ML3 2pL3 rc $rc"; }
n=0
while [ ! -e "$D/round2.done" ] && [ "$n" -lt 180 ]; do sleep 30; n=$((n + 1)); done
if [ -e "$D/round2.done" ]; then say "chain round2 ended: $(head -c 200 "$D/round2.done")"; else say "chain round2 not ended after 90 min"; fi
if ls "$O/2pLs3"/*.yuv > /dev/null 2>&1; then
  say "post 2pLs3 L4s"
  bash "$D/post1508.sh" 2pLs3 L4s || { r=$?; say "post 2pLs3 L4s rc $r"; rc=$r; }
else
  say "no 2pLs3 clip with frames on disk: nothing to post for 2pLs3 and L4s"
fi
say "done rc $rc"
echo "$rc" > "$R/POSTALL.rc"
exit "$rc"
