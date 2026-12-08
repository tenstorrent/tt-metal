#!/bin/bash
# task 1469, on the box: the render's own watch for other users while it runs (the guard on blx04 needs the ssh route,
# which was down for hours on 12-07). Started by job1469.sh just before the render; ends within a minute of its end.
#   watchdog1469.sh PID      PID = the job's pid, which becomes the render (ref1438.py) by exec
# Quad's tray soak: the render is stopped at once. A tray test sign: it leaves at its next saved forward. A process
# that is not ours (see busy1469.sh) at two looks 30 s apart: stopped at once. Each case leaves its line in $T/LEAVE,
# which also keeps a relaunch from starting; the forwards saved so far stay.
T=/mnt/raid/smarton/fasth3-t1469; P=${1:?pid}; last=
say() { echo "[watchdog $(date -u +%FT%TZ)] $*"; }
mine() { grep -q ref1438.py /proc/$P/cmdline 2> /dev/null; }
stop() { echo "$1" > $T/LEAVE; mine && kill $P; say "stopped at once: $1"; exit 0; }
sleep 45
say "watching pid $P"
while mine; do
  look=$(bash $T/bin/busy1469.sh 2> /dev/null)
  s=$(echo "$look" | grep -m 1 '^quad soak'); [ -n "$s" ] && stop "$s"
  s=$(echo "$look" | grep -m 1 '^tray test sign')
  [ -n "$s" ] && [ ! -e $T/LEAVE ] && { echo "$s" > $T/LEAVE; say "leave at the next saved forward: $s"; }
  hp=$(echo "$look" | sed -n 's/^process not ours: pid \([0-9]*\),.*/\1/p' | head -n 1)
  [ -n "$hp" ] && [ "$hp" = "$last" ] && stop "$(echo "$look" | grep -m 1 "^process not ours: pid $hp,")"
  last=$hp
  sleep 30
done
say "pid $P is no longer the render: the watchdog ends"
