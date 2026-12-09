#!/bin/bash
# Task #1644: the quick read of the nine-seed look as a step of its own. Usage: wideq1644.sh <rc file of the render chain>
# Waits for the render + fetch chain's rc file, then for blx04 to be free of a live stream (ttp occupancy, at most
# WIDEQ1644_GATE_MIN minutes, default 45), then runs wide1644.sh: with its marker file present that is the quick
# read alone, through fasth3-cpu. Starts no device job. Last line: WIDEQ1644 DONE rc=<n> (75: a wait ran out).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1644
RCF=$1
say() { echo "wideq1644 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
n=0
while [ ! -s "$RCF" ]; do
  n=$((n + 1))
  if [ $n -gt 720 ]; then say "the render chain has no rc file after 6 h"; echo "WIDEQ1644 DONE rc=75"; exit 75; fi
  sleep 30
done
rc=$(tr -dc '0-9' < "$RCF" | head -c 3)
if [ "$rc" != 0 ]; then say "render chain rc ${rc:-?}: no quick read"; echo "WIDEQ1644 DONE rc=${rc:-1}"; exit "${rc:-1}"; fi
say "render chain rc 0"
n=0
while :; do
  $P/harness/bin/ttp occupancy blx04 --step test > /dev/null 2>&1; o=$?
  [ $o = 75 ] || break
  n=$((n + 1))
  if [ $n -gt "${WIDEQ1644_GATE_MIN:-45}" ]; then say "blx04 is still held by a live stream"; echo "WIDEQ1644 DONE rc=75"; exit 75; fi
  [ $((n % 10)) = 1 ] && say "blx04 is held by a live stream: the quick read waits"
  sleep 60
done
bash $D/wide1644.sh; rc=$?
echo "WIDEQ1644 DONE rc=$rc"; exit $rc
