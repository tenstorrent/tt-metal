#!/bin/bash
# chain1841.sh: on yyz2-d30u08, the two arms of task 1841 one after the other on CPUs 32-55 (job1841.sh's header):
#   B (voice768): forward 1 only, for the like-for-like compare with our device dump; skipped once it is saved.
#   A (voice):    the authors' code as released, all 6 forwards and the decode; resumes after its last saved forward.
# After a reboot or a stop: start it again, it goes on where it was. An owner pauses it with an empty file named stop.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd)
say() { echo "[chain1841 $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-t1841) ;; *) say "STOP: this rig runs only from /mnt/raid/smarton/fasth3-t1841, not $T"; exit 3 ;; esac
cd $T
if [ -e $T/ref-voice768-s42/forward00.pt ]; then say "arm B: forward 1 is saved already"
else
  n=0  # its text state comes from the project host over the shared copy queue: one look a minute, at most 90 min
  until [ -e $T/SEED-voice768.sha256 ] && (cd $T && sha256sum -c --quiet SEED-voice768.sha256) 2> /dev/null; do
    n=$((n + 1)); [ $n -gt 90 ] && break; sleep 60
  done
  if [ $n -gt 90 ]; then say "arm B: no text state after 90 min, going on to arm A"; echo 6 > $T/chain-b.rc
  else
    C=voice768 STOP_AFTER=1 bash $T/bin/job1841.sh; b=$?
    echo $b > $T/chain-b.rc; say "arm B ended $b (75 with forward00.pt saved is its planned end)"
  fi
fi
[ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): arm A not started"; echo 75 > $T/chain-a.rc; exit 0; }
C=voice bash $T/bin/job1841.sh; a=$?
echo $a > $T/chain-a.rc; say "arm A ended $a"
exit 0
