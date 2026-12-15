#!/bin/bash
# move6367.sh: on the project host, detached. Order 6367 (2026-12-15): the ex2 seed 45 render leaves yyz2-d26u08,
# where it shared the cores with ex2 seed 46, and goes on alone on yyz2-c31u02 from its forward-1 state (57 MB; a
# block state is 1.67 GB, 23 min a hop). Steps: wait for forward00.pt on the source; copy it here and on to the
# other box, sha256 equal on all three; only then end the source right after its next block save (its own process
# group, bin/stopatsave.sh) and check that it is gone; start the render on the other box (15 threads up to the
# loop's first input, 28 from there on: the saved forward is read back only when that input has the same bits);
# read its log: forward 1 read back -> give ex2 seed 46 the freed cores (taskset on our own pid), put the block
# copy list on the new box, write state/ex2-s45/MOVED. Never two copies of the render: the start comes after the
# source is seen gone. If the other box does not start it, the render goes on on the source box from its newest block
# state with its old settings (rc 5); if it starts there but does not take the saved forward, it is stopped there and
# this script says so (rc 6): then it is started by hand, on one box only.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; X=$ROOT/tt-project/t1895/author; TTP=$ROOT/tt-project/harness/bin/ttp
T=/mnt/raid/smarton/fasth3-t1895; S=/home/smarton/fasth3/data/t1895-author/state/ex2-s45
A=yyz2-d26u08; B=yyz2-c31u02; D=$T/ref-ex2-s45; F=forward00.pt; NAME=${NAME:-ref-ex2-s45y}
CPUS_B=${CPUS_B:-0,3,20-31,32,35,52-63}; LOOP_B=${LOOP_B:-28}
RSH="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30"
say() { echo "[move6367 $(date -u +%FT%TZ)] $*"; }
pst() { TZ=America/Los_Angeles date '+%H:%M:%S PST %m-%d'; }
lockB() { timeout 290 $TTP lock --cpu $B -- "$@"; }
back() {  # the render goes on on the source box with its old settings
  say "the render goes on on $A (CPUS 0,3-16, 15 threads throughout) from its newest block state"
  $TTP detach --remote $A --dir $T/detach ref-ex2-s45z -- env CPUS=0,3-16 THREADS=15 LOOP_THREADS=0 bash $T/bin/chain1895a.sh ex2 45 2>&1 | head -3
}
alive() {  # alive HOST: 1 when the render the folder's pid file names still runs, 0 when not, empty when the box gave no answer
  timeout 40 $RSH $1 "p=\$(cat $D/pid 2>/dev/null); [ -n \"\$p\" ] && tr '\\0' ' ' < /proc/\$p/cmdline 2>/dev/null | grep -q 'ref1517.py flash .*--out $D ' && echo 1 || echo 0" < /dev/null
}
mkdir -p $S
h=""
for i in $(seq 240); do
  h=$(timeout 40 $RSH $A "cd $D && [ -s $F ] && sha256sum $F | cut -d' ' -f1" < /dev/null) || h=""
  [ ${#h} = 64 ] && break
  h=""; sleep 15
done
[ -n "$h" ] || { say "STOP: no $F on $A within an hour; nothing changed"; exit 3; }
say "$F on $A: sha256 $h (forward 1 has ended there)"
timeout 900 $TTP copy -- rsync -a --partial $A:$D/$F $S/$F < /dev/null || { say "STOP: the copy from $A failed; nothing changed"; exit 4; }
[ "$(sha256sum $S/$F | cut -d' ' -f1)" = "$h" ] || { say "STOP: the copy here differs from $A's file; nothing changed"; exit 4; }
hb=""
for i in 1 2 3; do
  lockB bash -c "$RSH $B 'mkdir -p $D' && $TTP copy -- rsync -a --partial $S/$F $B:$D/$F" < /dev/null &&
    hb=$(lockB $RSH $B "sha256sum $D/$F | cut -d' ' -f1" < /dev/null | grep -E '^[0-9a-f]{64}$' | tail -1)
  [ "$hb" = "$h" ] && break
  sleep 30
done
[ "$hb" = "$h" ] || { say "STOP: $F on $B is not equal to the source's ($hb); nothing changed"; exit 4; }
say "$F is on $B, sha256 equal on the three hosts"
# on the other box: the rig's lists must check before the source is ended
lockB $RSH $B "cd $T && sha256sum -c --quiet MANIFEST.sha256 SEED-ex2.sha256 && (cd noise-s45 && sha256sum -c --quiet ../noise-s45.sha256) && [ ! -e $D/DONE ] && ! { [ -e stop ] && [ ! -s stop ]; }" < /dev/null ||
  { say "STOP: the rig's lists do not check on $B (or a stop file lies there); nothing changed"; exit 4; }
out=$(timeout 1500 $RSH $A "bash $T/bin/stopatsave.sh ref-ex2-s45" < /dev/null); rc=$?
say "source: $out (rc $rc)"
left=""; for i in 1 2 3 4 5 6; do left=$(alive $A); [ -n "$left" ] && break; sleep 20; done
[ "$left" = 0 ] || { say "STOP: the source still runs on $A or gave no answer (alive: ${left:-no answer}, rc $rc); nothing started on $B"; exit 4; }
[ $rc = 0 ] || say "the stop script's session ended with rc $rc, but the render is gone from $A: going on"
stopped=$(pst); ok=0
for i in 1 2 3; do
  lockB $TTP detach --remote $B --dir $T/detach $NAME -- env CPUS=$CPUS_B THREADS=15 LOOP_THREADS=$LOOP_B bash $T/bin/chain1895a.sh ex2 45 < /dev/null 2>&1 | head -4
  [ ${PIPESTATUS[0]} = 0 ] && { ok=1; break; }
  lockB $RSH $B "[ -s $T/detach/$NAME.log ]" < /dev/null && { ok=1; break; }
  sleep 60
done
if [ $ok != 1 ]; then
  say "STOP: the render did not start on $B"
  # back to the source box only when the other box answers and has no log of the job (so nothing of it runs there)
  lockB $RSH $B "[ ! -e $T/detach/$NAME.log ] && [ ! -e $D/pid ]" < /dev/null && back || say "STOP: $B gives no clear answer: ex2 s45 runs nowhere, start it by hand"
  exit 5
fi
say "started $NAME on $B (CPUS $CPUS_B, 15 threads up to the loop, $LOOP_B from there)"
good=""; bad=""
for i in $(seq 40); do
  sleep 15
  lines=$(lockB $RSH $B "grep -E 'forward 1: |threads: |STOP|Traceback' $D/run.log 2>/dev/null | tail -6; tail -2 $T/detach/$NAME.log 2>/dev/null" < /dev/null) || continue
  grep -q "forward 1: read back from $F" <<< "$lines" && { good=$(grep -E 'forward 1: read back|threads: ' <<< "$lines" | tr '\n' ' ' | cut -c1-400); break; }
  grep -qE 'not used|computed again|Traceback|STOP' <<< "$lines" && { bad=$(tr '\n' ' ' <<< "$lines" | cut -c1-500); break; }
done
if [ -z "$good" ]; then
  say "STOP: $B did not take the saved forward: ${bad:-no line within 10 min}"
  lockB $RSH $B "bash $T/bin/stopatsave.sh ref-ex2-s45 now" < /dev/null
  say "STOP: ex2 s45 is ended on $A and its start on $B is stopped (render alive there: $(alive $B)): look at $B:$T/detach/$NAME.log, then start it by hand on one box only"
  exit 6
fi
say "on $B: $good"
pin=$(timeout 40 $RSH $A "p=\$(cat $T/ref-ex2-s46/pid); tr '\\0' ' ' < /proc/\$p/cmdline | grep -q 'ref1517.py flash .*--out $T/ref-ex2-s46 ' && taskset -a -cp 0,3-31 \$p > /dev/null && taskset -cp \$p" < /dev/null)
say "ex2 s46 on $A: $pin"
sed "s/^$A ex2-s45\b.*/$B ex2-s45/" $X/blockcopy1895.list > $X/blockcopy1895.list.tmp && mv $X/blockcopy1895.list.tmp $X/blockcopy1895.list
printf '%s\n' "ex2 s45 moved from $A to $B (order 6367): $F sha256 $h equal on both boxes and here; source ended $stopped ($out); $NAME on $B, CPUS $CPUS_B, 15 threads up to the loop's first input, $LOOP_B from there; $good; ex2 s46: $pin" > $S/MOVED.tmp && mv $S/MOVED.tmp $S/MOVED
say "MOVED written; block copy list now: $(grep -v '^ *#' $X/blockcopy1895.list | tr '\n' ';')"
