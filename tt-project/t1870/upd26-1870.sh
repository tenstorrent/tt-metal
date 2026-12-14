#!/bin/bash
# upd26-1870.sh: on yyz2-d26u08, the constructed CPU reference of task 1870 (Flash first + last pictures with a
# reference voice: forwards 1 and 2 only, no decode). Host CPUs only, no chip access, no token, nothing fetched and
# nothing installed: the venv and the weights are task 1841's, read in place under /home/smarton/fasth3-t1841;
# every file of this job lies under /home/smarton/fasth3-t1870 (the box's rule, message id 5096).
#  1. waits (one look a minute, at most 3 h) until the staged files (rig, inputs, noise, text state) are whole;
#  2. the set-up of cpujob1870.sh (hash checks of task 1841's weights against our lists, links);
#  3. the render at nice 19, at most 24 threads, once no other FastH3 render is pinned on its CPUs and 200 GB of
#     memory are available (one look a minute, at most WAIT_LANE minutes).
# Environment: CPUS (default 8-31: the lane task 1841's render holds until it ends), THREADS (default 24),
# WAIT_LANE (default 1320 min = 22 h). To start at once beside task 1841's render, name CPUs it is not pinned on
# and that do not share cores with it (see the "shares its core with" line of the log), e.g.
#   CPUS=0-7,32-39 THREADS=16 WAIT_LANE=0
# After a reboot or a stop: start it again, it goes on after the last saved forward. An owner pauses the render with
# an empty file named stop in this folder (it leaves between two forwards).
# From tt-project/t1841/upd26-1841.sh.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd)
say() { echo "[upd26-1870 $(date -u +%FT%TZ)] $*"; }
case $T in /home/smarton/fasth3-t1870) ;; *) say "STOP: this rig runs only from /home/smarton/fasth3-t1870, not $T"; exit 3 ;; esac
case $(hostname -s) in *d26u08) ;; *) say "STOP: this script is for yyz2-d26u08, not $(hostname -s)"; exit 3 ;; esac
CPUS=${CPUS:-8-31}; THREADS=${THREADS:-24}; WAIT_LANE=${WAIT_LANE:-1320}
OUT=$T/ref-flv-s42
mkdir -p $T/home; cd $T
n=0  # the rig, the noise files and the text state come from the project host over the shared copy queue
until (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256 && nice -n 19 sha256sum -c --quiet SEED.sha256) > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -gt 180 ] && { say "STOP: after 3 h the staged files (rig, noise, text state) are not whole"; echo 6 > $T/upd.rc; exit 6; }
  [ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): leaving"; exit 75; }
  sleep 60
done
say "the staged files are whole (waited $n min for them)"
bash $T/bin/cpujob1870.sh setup; s=$?
[ $s = 0 ] || { say "STOP: the set-up ended $s"; echo $s > $T/upd.rc; exit $s; }
CPUS=$CPUS THREADS=$THREADS WAIT_LANE=$WAIT_LANE STOP_AFTER=2 bash $T/bin/cpujob1870.sh; a=$?
have=$(ls $OUT/forward??.pt 2>/dev/null | wc -l)
if [ "$have" -ge 2 ]; then  # the render leaves with 75 once two forwards are saved: that is the good end
  (cd $OUT && sha256sum forward00.pt forward01.pt layout.json > FORWARDS.sha256 && date -u +%FT%TZ > FORWARDS-DONE)
  say "forwards 1 and 2 are saved (render ended $a): $(du -ch $OUT/forward0[01].pt | tail -n 1 | cut -f1); to bring back: forward00.pt forward01.pt layout.json run.log progress.jsonl FORWARDS.sha256 from $OUT"
  echo 0 > $T/upd.rc
else
  say "the render ended $a with $have of 2 forwards saved (75: paused or the lane was not free; start again to go on)"
  echo $a > $T/upd.rc
fi
exit 0
