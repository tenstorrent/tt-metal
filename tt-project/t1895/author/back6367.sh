#!/bin/bash
# back6367.sh: on the project host, detached. Coordinator's decision (b) of 2026-12-15 15:55 PST (after ltx-rt-mac's note
# facac4c1c6baf89c): when a block computed with 15 and with 30 threads is not equal byte for byte, ex2 seed 46, which
# has run with 30 loop threads since block 46 of forward 1, goes back to its last block state saved under 15 threads
# (block 45 of forward 1, kept in keep6367/ex2-s46/ on yyz2-d26u08) and goes on from there with 15 threads throughout
# on its first CPUs (17-31). The 30-thread run is ended right after its next block save (its own process group,
# bin/stopatsave.sh); its forward00.pt and block states go to aside-30threads/ in the render's folder, labelled, unused.
# Never two copies: the start comes after the 30-thread run is seen gone.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp
T=/mnt/raid/smarton/fasth3-t1895; S=/home/smarton/fasth3/data/t1895-author/state/ex2-s46
A=yyz2-d26u08; D=$T/ref-ex2-s46; K=$T/keep6367/ex2-s46; F=blockstate-f1-b45.pt; NAME=${NAME:-ref-ex2-s46r}
H=7068d2d6a08b53f202ca390a330837f01eac459ca43372539da7f09295425162; TS=c0a79d9d645243fd116ba4df66de3929981b9dd3e00d5d42c513731d1eabcacb
RSH="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30"
say() { echo "[back6367 $(date -u +%FT%TZ)] $*"; }
pst() { TZ=America/Los_Angeles date '+%H:%M:%S PST %m-%d'; }
alive() { timeout 40 $RSH $A "p=\$(cat $D/pid 2>/dev/null); [ -n \"\$p\" ] && tr '\\0' ' ' < /proc/\$p/cmdline 2>/dev/null | grep -q 'ref1517.py flash .*--out $D ' && echo 1 || echo 0" < /dev/null; }
mkdir -p $S
h=$(timeout 200 $RSH $A "nice -n 19 sha256sum $K/$F | cut -d' ' -f1" < /dev/null)
[ "$h" = $H ] || { say "STOP: the kept 15-thread state is not whole on $A ($h); nothing changed"; exit 4; }
out=$(timeout 1500 $RSH $A "bash $T/bin/stopatsave.sh ref-ex2-s46" < /dev/null); rc=$?
say "the 30-thread run: $out (rc $rc)"
left=""; for i in 1 2 3 4 5 6; do left=$(alive); [ -n "$left" ] && break; sleep 20; done
[ "$left" = 0 ] || { say "STOP: the 30-thread run still runs on $A or gave no answer (alive: ${left:-no answer}); nothing else changed"; exit 4; }
stopped=$(pst)
moved=$(timeout 100 $RSH $A "cd $D && mkdir -p aside-30threads && tail -1 run.log | cut -c1-120 > aside-30threads/LAST-LINE && for f in forward0?.pt blockstate-f?-b??.pt blockstate-f?-b??.pt.sha256; do [ -e \$f ] && mv \$f aside-30threads/; done; echo 'ex2 seed 46: forward 1 from block 46 on (and what followed) was computed with 30 loop threads, 2026-12-15 15:37 to $stopped (order 6367). Not shown equal to 15 threads: kept here, labelled, not used for the reference.' > aside-30threads/README; ls aside-30threads | tr '\n' ' '; ln $K/$F $F && echo '$H  $F' > $F.sha256 && sha256sum -c --quiet $F.sha256 && echo IN-PLACE" < /dev/null)
say "aside: $moved"
grep -q IN-PLACE <<< "$moved" || { say "STOP: the 15-thread state is not in place on $A: ex2 s46 runs nowhere, start it by hand"; exit 6; }
# run.log is appended: the line of the earlier start from block 45 (the 30-thread run) is in it already, so count
n0=$(timeout 40 $RSH $A "grep -c 'forward 1: goes on after block 45 from $F' $D/run.log" < /dev/null | grep -E '^[0-9]+$' | tail -1); n0=${n0:-0}
ok=0
for i in 1 2 3; do
  $TTP detach --remote $A --dir $T/detach $NAME -- env CPUS=17-31 THREADS=15 LOOP_THREADS=0 bash $T/bin/chain1895a.sh ex2 46 < /dev/null 2>&1 | head -4
  [ ${PIPESTATUS[0]} = 0 ] && { ok=1; break; }
  timeout 40 $RSH $A "[ -s $T/detach/$NAME.log ]" < /dev/null && { ok=1; break; }
  sleep 60
done
[ $ok = 1 ] || { say "STOP: the 15-thread run did not start on $A: ex2 s46 runs nowhere, start it by hand"; exit 6; }
good=""
for i in $(seq 40); do
  sleep 15
  lines=$(timeout 40 $RSH $A "grep -E 'render: ' $T/detach/$NAME.log | tail -1; grep -E 'forward 1: goes on after block 45 from $F|STOP|Traceback|not used' $D/run.log | tail -3; echo N=\$(grep -c 'forward 1: goes on after block 45 from $F' $D/run.log)" < /dev/null) || continue
  n1=$(grep -oE '^N=[0-9]+' <<< "$lines" | tail -1 | cut -c3-); [ "${n1:-0}" -gt "$n0" ] || continue
  grep -q "goes on after block 45 from $F (tensor sha256 $TS" <<< "$lines" && { good=$(tr '\n' ' ' <<< "$lines" | cut -c1-500); break; }
done
[ -n "$good" ] || { say "STOP: no line that it goes on after block 45 within 10 min: look at $A:$D/run.log (alive: $(alive))"; exit 5; }
say "on again: $good"
printf '%s\n' "ex2 s46 back to 15 threads (coordinator's decision b, 2026-12-15): 30-thread run ended $stopped ($out); aside-30threads/: $(sed 's/IN-PLACE//' <<< "$moved"); $NAME on $A, CPUS 17-31, 15 threads throughout, from $F (file sha256 $H, tensor sha256 $TS); $good" > $S/BACK.tmp && mv $S/BACK.tmp $S/BACK
say "BACK written"
