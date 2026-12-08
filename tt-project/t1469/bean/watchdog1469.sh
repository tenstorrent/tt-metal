#!/bin/bash
# task 1469, on the box: the render's own watch for other users while it runs (the guard on blx04 needs the ssh route,
# which was down for hours on 12-07). Started by job1469.sh just before the render; ends within a minute of its end.
#   watchdog1469.sh PID      PID = the job's pid, which becomes the render (ref1438.py) by exec
# Quad's tray soak or a serving worker: the render is stopped at once. A tray test sign: it leaves at its next saved
# forward. A process that is not ours (see busy1469.sh) at two looks 30 s apart: stopped at once. Each case leaves its
# line in $T/LEAVE, which also keeps a relaunch from starting; the forwards saved so far stay.
# A device job under the box's broker (line "info: broker job"): the render is paused (SIGSTOP to our own pid, so the
# job has the host's cores and memory bandwidth to itself) and goes on (SIGCONT) once two looks in a row show none.
# Paused for PAUSE_MAX seconds on end, it is stopped instead, so its memory is not held for a long holder.
# LOOK, NAP, FIRST and PAUSE_MAX are settings for the test of this script only.
T=${T:-/mnt/raid/smarton/fasth3-t1469}; P=${1:?pid}; last=; paused=0; pstart=0; quiet=0; total=0
LOOK=${LOOK:-bash $T/bin/busy1469.sh}; NAP=${NAP:-30}; PAUSE_MAX=${PAUSE_MAX:-2400}
say() { echo "[watchdog $(date -u +%FT%TZ)] $*"; }
mine() { grep -q ref1438.py /proc/$P/cmdline 2> /dev/null; }
stop() { echo "$1" > $T/LEAVE; mine && { kill $P; kill -CONT $P; }; say "stopped at once: $1"; exit 0; }
sleep ${FIRST:-45}
say "watching pid $P"
while mine; do
  look=$($LOOK 2> /dev/null)
  s=$(echo "$look" | grep -m 1 '^quad soak\|^serving worker'); [ -n "$s" ] && stop "$s"
  s=$(echo "$look" | grep -m 1 '^tray test sign')
  [ -n "$s" ] && [ ! -e $T/LEAVE ] && { echo "$s" > $T/LEAVE; say "leave at the next saved forward: $s"; }
  hp=$(echo "$look" | sed -n 's/^process not ours: pid \([0-9]*\),.*/\1/p' | head -n 1)
  [ -n "$hp" ] && [ "$hp" = "$last" ] && stop "$(echo "$look" | grep -m 1 "^process not ours: pid $hp,")"
  last=$hp
  s=$(echo "$look" | grep -m 1 '^info: broker job')
  if [ -n "$s" ]; then
    quiet=0
    if [ $paused = 0 ]; then
      mine && kill -STOP $P && { paused=1; pstart=$(date +%s); say "paused while a broker job runs: $s"; }
    elif [ $(($(date +%s) - pstart)) -ge $PAUSE_MAX ]; then
      stop "paused for $((PAUSE_MAX / 60)) min on end by broker jobs: $s"
    fi
  elif [ $paused = 1 ]; then
    quiet=$((quiet + 1))
    if [ $quiet -ge 2 ]; then
      mine && kill -CONT $P
      paused=0; total=$((total + $(date +%s) - pstart)); say "went on after a pause of $(($(date +%s) - pstart)) s (paused $total s in all)"
    fi
  fi
  sleep $NAP
done
say "pid $P is no longer the render: the watchdog ends"
