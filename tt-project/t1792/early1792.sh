#!/bin/bash
# early1792.sh   (task 1792) the 4-step first + last per-forward rows before the reference's decode has ended.
# The authors' 4-step first + last run on yyz2-d35u02 (ref-fl-s42-f4) saved its 4 forwards and its final latents at
# 23:51 PST 12-13 and was paused 3 minutes into its decode (coordinator, order 5706: the serving project times its
# stream there). The per-forward rows need no decode. This job looks once a minute, from 01:00 PST, at the state of
# the two paused pids (read only: it sends no signal to anything) and writes it to rows/d35-state.txt for the wake
# probe. Once pid 1432159 has left state T (the coordinator resumed it, so the stream timing is over) it copies the
# saved forwards and final latents through this host to yyz2-c21u08:ref-fl-s42-f4/ (no DONE: relay1792.sh brings the
# decode's files and DONE later, and rsync skips what is there) and runs the compare there into files of its own
# (cmp/fl4-early-forwards.*), so the watcher's later rows stay apart. Marker: rows/fl4early.made.
# Start: ttp detach --step none --idle-ok "waits on the paused render on yyz2-d35u02" early -- bash tt-project/t1792/early1792.sh
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/flash-authors-ref; TTP=$R/tt-project/harness/bin/ttp
B=yyz2-d35u02; A=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-t1792; r=ref-fl-s42-f4
MINE=1432159; FOLD=1423027   # mine; task 1825's fold check
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=12"; RS="ssh -o BatchMode=yes -o ConnectTimeout=20"
START=${START:-1797238800}; END=${END:-1797246000}   # look from 01:00 PST, give up at 03:00 PST 12-14
say() { echo "early1792 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
locked() { local b=$1; shift; $TTP lock --cpu --timeout 300 $b -- "$@"; local rc=$?; [ $rc = 75 ] || return $rc; say "the lock of $b was busy for 5 min: without the lock (update 21:20 PST): $*" >&2; "$@"; }
rows() {
  mkdir -p $D/relay/$r
  locked $B $TTP copy -- rsync -a --include 'forward??.pt' --include final-latents.pt --include final-audio-latents.pt \
    --include progress.jsonl --exclude '*' -e "$RS" $B:$T/$r/ $D/relay/$r/ || return 6
  (cd $D/relay/$r && sha256sum forward??.pt final-latents.pt > EARLY.sha256) || return 6
  locked $A $TTP copy -- rsync -a --exclude DONE -e "$RS" $D/relay/$r/ $A:$T/$r/ || return 6
  locked $A timeout 280 $SSH $A "cd $T/$r && nice -n 19 sha256sum -c --quiet EARLY.sha256 || exit 6
cd $T && nice -n 19 taskset -c 0-7,32-39 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 venv/bin/python -I cmp/cmp1792.py --dev dev-out/fl4 --ref $r --case fl \
  --forwards 4 --arms dense,s23,s24 --noise noise-fl-s42 --out cmp/fl4-early-forwards.jsonl > cmp/fl4-early-forwards.txt 2>&1; rc=\$?
cat cmp/fl4-early-forwards.txt; echo \"cmp fl4 early: rc \$rc\"; exit \$rc" > $D/rows/fl4-early-forwards.txt 2>&1
}
made=0; [ ! -e $D/rows/fl4early.made ] || made=1
now=$(date +%s); [ "$now" -ge "$START" ] || sleep $((START - now))
while [ "$(date +%s)" -lt "$END" ]; do
  st=$(timeout 25 $SSH $B "echo \"\$(ps -o stat= -p $MINE || echo gone) \$(ps -o stat= -p $FOLD || echo gone)\"" 2> /dev/null) || st=
  if [ -n "$st" ]; then
    set -- $st; s1=${1:-gone}; s2=${2:-gone}
    echo "$(date +%s) $s1 $s2" > $D/rows/d35-state.txt.new && mv $D/rows/d35-state.txt.new $D/rows/d35-state.txt
    if [ $made = 0 ] && [ "${s1#T}" = "$s1" ]; then
      say "pid $MINE left state T ($s1)"; TZ=America/Los_Angeles date +"%H:%M PST" > $D/rows/d35-resumed.txt
      rows; rc=$?; echo "early rows rc $rc" > $D/rows/fl4early.made; made=1; say "early rows: rc $rc"
    fi
    if [ $made = 1 ] && [ "${s2#T}" = "$s2" ]; then say "both pids left state T ($s1 $s2)"; exit 0; fi
  fi
  sleep 60
done
say "gave up at the end time"; exit 4
