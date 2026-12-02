#!/bin/bash
# follow1123.sh <base> <rc file of the sequence that runs now>   (run detached: ttp detach ... --idle-ok)
# Builds the base's H3-layout folder again with the sequence's own record files (chains/hybrid-<base>.log/.rc), waits for
# the running sequence to end (its .rc file appears) and then starts seq1123s.sh, which finds the folder built and runs
# the base's rows. Never two sequences at once: this one starts only after the other's .rc file is there.
# Why: the builds of v1n and v1nm025 stopped at 15:26 PST 12-02 on hybrid1123.py's dtype check (fixed there), and a
# running sequence never starts a failed build again. A base that is not named stays held (v1nm025: its two rows need
# 4 jobs more than the task's cap of 14 leaves).
set -u
B=${1:?base}; OLD=${2:?the running sequence rc file}
D=$(cd "$(dirname "$0")" && pwd); C=$D/chains; R=/home/smarton/fasth3/data/t1123
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
log() { echo "$(now) follow: $*"; echo "$(now) follow: $*" >> $C/seq.log; }
if [ "$(cat $C/hybrid-$B.rc 2> /dev/null)" = 0 ] && [ -e $R/h3-layout/$B/SOURCE.json ]; then
  log "base $B: its folder is there, no build"
else
  mem=$(awk '/MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo)
  [ "$mem" -ge 120 ] || { log "base $B: not built, $mem G of memory available, under 120"; exit 3; }
  gate=$(bash $D/seq1123s.sh --gate 2>&1 | grep -a 'gate: 63 G more')
  [[ "$gate" = *": room" ]] || { log "base $B: not built, the disk check leaves no room for 63 G ($gate)"; exit 4; }
  rm -f $C/hybrid-$B.rc
  log "base $B: build started again (the builder casts the file's tensors to base H3's dtype)"
  rm -f $C/hybrid-$B.pid  # the failed build's: no pid of this shell there, it becomes the sequence's own below
  bash $D/hybrid1123.sh $B > $C/hybrid-$B.log 2>&1; rc=$?
  echo $rc > $C/hybrid-$B.rc
  [ $rc = 0 ] && [ -e $R/h3-layout/$B/SOURCE.json ] || {
    log "base $B build failed rc=$rc: $(grep -aE 'AssertionError|Error|HYBRID1123' $C/hybrid-$B.log | tail -2 | tr '\n' ' ' | cut -c1-400)"; exit 1; }
  log "base $B: built: $(tail -3 $C/hybrid-$B.log | grep -a 'HYBRID1123' | tail -1 | cut -c1-200)"
fi
t=0
while [ ! -e "$OLD" ]; do
  [ $t -lt 720 ] || { log "the running sequence did not end in 6 hours: nothing started"; exit 5; }
  t=$((t + 1)); sleep 30
done
log "the earlier sequence ended (code $(head -c 20 "$OLD" | tr -d '\n')): the next one starts"
exec bash $D/seq1123s.sh
