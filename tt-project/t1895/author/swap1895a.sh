#!/bin/bash
# swap1895a.sh: on yyz2-c21u08 (run 7653, 2026-12-15). ex4 seed 46 renders on 6 threads (CPUs 0,3-7) at about 725 s
# a block; ex4 seed 45 on CPUs 8-31 has made its six forwards and decodes. Once seed 45's process has ended, seed 46
# gets the box's 30 whole cores that our two renders held (CPUs 0,3-31; 1 and 2 are not ours):
#   - its old process is at block 31 or later of a forward: it leaves after that forward by the rig's own stop file;
#   - else it is ended by its own pid (pid file, owner and command line checked) and that forward is made again;
# then chain1895a.sh ex4 46 resumes after the last saved forward with 30 threads.
# Host CPUs only, no chip access, no token. It touches only this task's two renders and files under $T.
# An empty stop file (an owner's pause) ends it without a change.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-t1895
say() { echo "[swap1895a $(date -u +%FT%TZ)] $*"; }
case $(hostname -s) in *c21u08*) ;; *) say "STOP: this is $(hostname -s), not yyz2-c21u08"; exit 3 ;; esac
mine() {  # mine PID FOLDER: PID is a live ref1517.py of ours that writes to FOLDER
  [ -n "$1" ] && [ -r /proc/$1/cmdline ] && [ "$(stat -c %u /proc/$1 2>/dev/null)" = "$(id -u)" ] &&
    tr '\0' ' ' < /proc/$1/cmdline | grep -q "ref1517.py flash .*--out $T/$2 "
}
paused() { [ -e $T/stop ] && [ ! -s $T/stop ]; }
A=$(cat $T/ref-ex4-s45/pid 2>/dev/null); B=$(cat $T/ref-ex4-s46/pid 2>/dev/null)
say "waiting for ex4 s45 (pid $A) to end; ex4 s46 is pid $B"
n=0
while mine "$A" ref-ex4-s45; do
  paused && { say "an empty stop file is here (an owner's pause): leaving, nothing changed"; exit 75; }
  n=$((n + 1)); [ $n -gt 720 ] && { say "STOP: after 12 h ex4 s45 still runs: nothing changed"; exit 6; }
  sleep 60
done
say "ex4 s45's process has ended after $n min: $(ls $T/ref-ex4-s45/frames 2>/dev/null | wc -l) frames, DONE $(ls $T/ref-ex4-s45/DONE 2>/dev/null | wc -l)"
paused && { say "an empty stop file is here (an owner's pause): leaving, nothing changed"; exit 75; }
if mine "$B" ref-ex4-s46; then
  saved=$(ls $T/ref-ex4-s46/forward??.pt 2>/dev/null | wc -l)
  line=$(grep -a 'block [0-9]*/50' $T/ref-ex4-s46/run.log | tail -n 1)
  f=$(echo "$line" | sed -n 's/.*forward \([0-9]*\): block.*/\1/p'); f=${f:-0}
  b=$(echo "$line" | sed -n 's/.*block \([0-9]*\)\/50.*/\1/p'); b=${b:-0}
  [ "$f" -le "$saved" ] && b=0   # that forward is saved already: the next one has just begun
  if [ "$b" -ge 31 ]; then
    say "ex4 s46 is at block $b/50 of forward $f ($saved saved): it leaves after this forward (stop file)"
    echo "task 1895 swap1895a: ex4 s46 moves to CPUs 0,3-31" > $T/stop
    n=0
    while mine "$B" ref-ex4-s46; do n=$((n + 1)); [ $n -gt 600 ] && break; sleep 30; done   # at most 5 h
  fi
  if mine "$B" ref-ex4-s46; then
    say "ex4 s46 (block $b/50, $(ls $T/ref-ex4-s46/forward??.pt 2>/dev/null | wc -l) forwards saved) is ended by its own pid $B; the forward at hand is made again"
    kill -TERM "$B"
    n=0
    while mine "$B" ref-ex4-s46; do
      n=$((n + 1)); [ $n -eq 9 ] && kill -KILL "$B"
      [ $n -gt 30 ] && { say "STOP: pid $B does not end"; exit 6; }
      sleep 10
    done
  fi
  say "the old ex4 s46 process is gone"
else
  say "ex4 s46's old process (pid $B) does not run"
fi
[ -s $T/stop ] && rm -f $T/stop
n=0
while l=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1); [ "$l" -gt 24 ] && [ $n -lt 20 ]; do n=$((n + 1)); sleep 30; done
say "load $l: ex4 s46 starts on CPUs 0,3-31 with 30 threads; $(ls $T/ref-ex4-s46/forward??.pt 2>/dev/null | wc -l) forwards are saved"
exec env CPUS=0,3-31 THREADS=30 WAIT_MIN=20 bash $T/bin/chain1895a.sh ex4 46
