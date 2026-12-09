#!/bin/bash
# Task 1495, on the box: the render's own watch for other users while it runs (the guard on blx04 needs the ssh route,
# which is down for hours at a time). Started by job1495.sh before the first piece; ends within a minute of the job.
#   watchdog1495.sh PID      PID = the pid of job1495.sh
# It stops nothing itself. On Quad's tray soak, a tray test sign, or a process that is not ours (see busy1495.sh) seen
# with the same pid at two looks 30 s apart, it writes the stop file <T>/STOP with the line it saw: job1495.sh then
# ends once the forward under way is saved (exit 75), and the stop file keeps a new start off until go1495.sh takes
# it away after its own checks.
T=${T1495:-/mnt/raid/smarton/fasth3-t1495}; P=${1:?pid}; last=
say() { echo "[watchdog $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }
mine() { grep -q job1495.sh "/proc/$P/cmdline" 2> /dev/null; }
ask() { [ -e $T/STOP ] || { echo "watchdog on $(hostname -s): $1" > $T/STOP; say "stop file written, the job ends once the forward under way is saved: $1"; }; }
sleep 45
say "watching pid $P"
while mine; do
  look=$(bash $T/bin/busy1495.sh run 2> /dev/null | grep -v -e '^process not ours: .* user smarton, /home/smarton/fasth3-[a-z0-9]*/')  # FastH3's own lane process is not another owner's
  s=$(echo "$look" | grep -m 1 '^quad soak'); [ -n "$s" ] && ask "$s"
  s=$(echo "$look" | grep -m 1 '^tray test sign'); [ -n "$s" ] && ask "$s"
  hp=$(echo "$look" | sed -n 's/^process not ours: pid \([0-9]*\),.*/\1/p' | head -n 1)
  [ -n "$hp" ] && [ "$hp" = "$last" ] && ask "$(echo "$look" | grep -m 1 "^process not ours: pid $hp,")"
  last=$hp
  sleep 30
done
say "pid $P is no longer the job: the watchdog ends"
