#!/bin/bash
# then1526.sh (no arguments): waits until task 1526's blx04 chain (chain1526.sh) has ended, then runs the CPU reads
# (after1526.sh), so one wake finds the chain's result and the picture, audio and VBench tables together.
# It waits on the chain's done marker t1526/chain1526.done, or on the chain driver's pid (t1526/chain1526.pid) being
# gone; it touches no device and starts no device job. Each new line of the chain's state file (a job sent or ended)
# goes to the daemon as a progress report. after1526.sh itself does nothing unless the marker is there and GAIN.txt
# says `GAIN PASS`. Exit: after1526.sh's.
#   ttp detach then1526b --idle-ok "waits on the blx04 chain, then on the scoring host" -- bash <this file>
set -u
D=$(cd "$(dirname "$0")" && pwd)
TTP=$D/../harness/bin/ttp
PID=$(cat "$D/chain1526.pid" 2>/dev/null || echo 0)
n=0
seen=$(wc -l < "$D/chain1526.state" 2>/dev/null || echo 0)
while [ ! -e "$D/chain1526.done" ] && [ "$PID" -gt 1 ] && kill -0 "$PID" 2>/dev/null; do
  n=$((n + 1))
  now=$(wc -l < "$D/chain1526.state" 2>/dev/null || echo 0)
  if [ "$now" -gt "$seen" ]; then
    seen=$now
    "$TTP" progress report result --key chain1526 "chain1526 on blx04: $(tail -1 "$D/chain1526.state" | tr '\t' ' ')" > /dev/null 2>&1 || true
  fi
  sleep 60
done
echo "then1526: the chain ended after $n probes ($(TZ=America/Los_Angeles date '+%H:%M PST')); done marker: $(head -2 "$D/chain1526.done" 2>/dev/null | tr '\n' ' ')"
"$TTP" progress report result --key chain1526 "chain1526 ended: $(head -2 "$D/chain1526.done" 2>/dev/null | tr '\n' ' ')" > /dev/null 2>&1 || true
exec bash "$D/after1526.sh"
