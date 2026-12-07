#!/bin/bash
# task 1420: watches one seed's CPU reference render on a Beanfield box (the job ttp detach --remote started there as
# bean-s<SEED>): a result row per forward computed there, one projected note from the block rows, ROWS hyperflow-cpu
# <host>-rate after the first forward computed there, and at the end the lossless frames fetched to blx04 and post1420.sh
# run beside the device twins. Safe to rerun from the start: what it has posted is kept in a state file.
# STOP_BLX=1 (seed 44 only): the hand-over of the 02:10 PST 12-07 update, rule 3: once this box has kept more forwards
# than blx04's render of seed 44, computed one itself faster than blx04's 154 min, is alive and has block rows in the next
# forward, the blx04 render (detached job chain1420c of run 5119) is ended with ttp detach --stop; its forward files stay.
# Exit 0: frames here and post done. Exit 1: the remote job ended without DONE, or the frames could not be fetched.
#   watch1420.sh ALIAS SEED     (ttp detach beanw-s<SEED> --resumable --idle-ok ... -- bash watch1420.sh ALIAS SEED)
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1420
A=${1:?ssh alias}; SEED=${2:?seed}; T=/home/smarton/fasth3-ref1420; THREADS=${THREADS:-28}; CPUS=${CPUS:-4-31}  # CPUS: for the notes only
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"; LOG=$D/bean-$A-s$SEED.log; ST=$D/bean-$A-s$SEED.state
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
pst() { TZ=America/Los_Angeles date +"%H:%M PST %m-%d"; }
pst_at() { TZ=America/Los_Angeles date -d "@$1" +"%H:%M PST %m-%d"; }
rsh() { timeout 90 $SSH "$A" "$1" < /dev/null; }
field() { echo "$1" | grep -o "$2=[^ ]*" | head -1 | cut -d= -f2; }
num() { echo "$1" | grep -o "\"$2\": [0-9.]*" | head -1 | grep -o '[0-9.]*$'; }
what="authors' code (Video-Rebirth/hyperflow) on CPU, fp32, dense attention, HyperFlow 8 forwards, 107 frames 1344x768, hedgehog ex4, seed $SEED"
proj=0; meas=0; seen=-1; dead=0; stopped=0
[ -f "$ST" ] && . "$ST"
keep() { printf 'proj=%s; meas=%s; seen=%s; stopped=%s\n' $proj $meas $seen $stopped > "$ST.tmp" && mv "$ST.tmp" "$ST"; }
while :; do
  st=$(rsh "bash $T/bin/status1420.sh $SEED; echo \"job: \$(cat $T/detach/bean-s$SEED.rc 2> /dev/null | head -1 | cut -c1-20)\"; p=\$(head -1 $T/ref-s$SEED/pid 2> /dev/null); [ -n \"\$p\" ] && [ -d /proc/\$p ] && echo alive: 1 || echo alive: 0") || { sleep 240; continue; }
  n=$(field "$st" fwd); n=${n:-0}
  [ "$seen" = -1 ] && seen=$n  # forward files staged from blx04 (seed 44's first) are not this box's work
  while [ "$seen" -lt "$n" ]; do
    seen=$((seen + 1))
    "$TTP" progress report result --key "bean-s$SEED-f$seen" "$A seed $SEED: forward $seen of 8 kept at $(pst)" > /dev/null 2>&1
    [ "${PROG:-0}" = 1 ] && "$TTP" obligation progress o569 "CPU reference of seed $SEED on $A: forward $seen of 8 kept at $(pst)" --task 1420 > /dev/null 2>&1
  done
  first=$(echo "$st" | grep '^fwd:' | grep -o 'forward [0-9]*: [0-9.]* min' | head -1)  # the first forward computed on this box
  m=$(echo "$first" | grep -o '[0-9.]* min' | cut -d' ' -f1)
  blk=$(echo "$st" | grep '^blk:'); bf=$(num "$blk" forward); b=$(num "$blk" block); nb=$(num "$blk" blocks); s=$(num "$blk" seconds)
  if [ $meas = 0 ] && [ -n "$first" ]; then
    meas=1; left=$((8 - n))
    hx=$(echo "$st" | grep -E 'read back from|input differs' | sed 's/^\[[^]]*\] //' | cut -c1-150 | tr '\n' ';')
    end=$(awk -v m="$m" -v l="$left" -v now="$(date +%s)" 'BEGIN { printf "%d", now + m * 60 * l }')
    "$TTP" note "ROWS hyperflow-cpu $A-rate at $(pst): host $A ($(field "$st" node)), $THREADS threads on CPUs $CPUS; $what. $first (measured: $(awk -v m="$m" 'BEGIN { printf "%.0f", m * 60 }') s a forward); $n of 8 forward files on the box. Which host computed what: ${hx:-every forward so far was computed on this box.} Estimate, not a measurement: the last forward ends about $(pst_at "$end"), the decode after it (its time on this host is not measured yet). Log on the box: $T/ref-s$SEED/run.log." > /dev/null 2>&1
    "$TTP" obligation progress o569 "$A seed $SEED: $first, $n forwards kept at $(pst)" --task 1420 > /dev/null 2>&1
    say "rate note: $first; $n kept"
  fi
  keep
  [ "$(field "$st" done)" = 1 ] && break
  if [ $proj = 0 ] && [ $meas = 0 ] && [ -n "$b" ] && [ "$b" -ge 8 ]; then
    proj=1; keep
    "$TTP" note "ROWS hyperflow-cpu $A-rate (projected, an estimate: its first forward here still runs) at $(pst): host $A, $THREADS threads on CPUs $CPUS; $what. Forward $bf: block $b of $nb after $s s, so a forward takes about $(awk -v s="$s" -v b="$b" -v n="$nb" 'BEGIN { printf "%.0f", s * n / b / 60 }') min and 8 forwards about $(awk -v s="$s" -v b="$b" -v n="$nb" 'BEGIN { printf "%.1f", s * n / b * 8 / 3600 }') h (from the blocks, not a measured forward); $n forward files on the box." > /dev/null 2>&1
    say "rate note (projected): forward $bf block $b/$nb at $s s"
  fi
  if [ "${STOP_BLX:-0}" = 1 ] && [ $stopped = 0 ] && [ $meas = 1 ] && [ ! -e $D/ref-s44/DONE ] && [ ! -e $D/blx04-s44-ended ]; then
    nx=$(ls $D/ref-s44/forward[0-9][0-9].pt 2> /dev/null | wc -l)  # forwards the blx04 render has kept
    if [ "$n" -gt "$nx" ] && [ -n "$bf" ] && [ "$bf" -gt "$n" ] && echo "$st" | grep -q '^alive: 1' \
       && awk -v m="$m" 'BEGIN { exit !(m > 0 && m < 154) }'; then
      why="task 1420, update of 02:10 PST 12-07 rule 3: $A has kept forward $n of seed 44 ($m min a forward against 154 on blx04), is alive and in forward $bf; blx04 kept $nx"
      "$TTP" detach --stop $R/tt-project/state/runs/5119/chain1420c.rc --why "$why" >> "$LOG" 2>&1; src=$?
      stopped=1; keep; p=$(head -1 $D/ref-s44/pid 2> /dev/null); sleep 15
      if [ $src = 0 ] && { [ -z "$p" ] || [ ! -d /proc/$p ]; }; then
        echo "$(pst): $why" > $D/blx04-s44-ended
        "$TTP" note "t1420: the blx04 render of seed 44 was ended at $(pst) (ttp detach --stop chain1420c), as the 02:10 PST update orders: $A has kept forward $n of 8 ($m min a forward against 154 min on blx04) and is in forward $bf; blx04 had kept $nx. Its 12 threads on CPUs 48-63 and about 150 GB of memory on blx04 are free. blx04's forward files stay in $D/ref-s44." > /dev/null 2>&1
        say "blx04 render ended: $why"
      else
        "$TTP" note "t1420: ttp detach --stop chain1420c did not end the blx04 render of seed 44 at $(pst) (rc $src; render process $p $([ -n "$p" ] && [ -d /proc/$p ] && echo still runs || echo gone)); it is left as it is for the next run of task 1420." > /dev/null 2>&1
        say "blx04 render not ended: stop rc $src"
      fi
    fi
  fi
  if echo "$st" | grep -q '^job: [0-9]'; then  # the remote job wrote its exit code and DONE is not there
    dead=$((dead + 1))
    if [ $dead -ge 2 ]; then
      tail=$(rsh "tail -n 20 $T/detach/bean-s$SEED.log | cut -c1-200; echo FIRST-ERROR:; grep -n -m 1 -E 'error|Error|FAILED|Traceback|refus|STOP' $T/detach/bean-s$SEED.log $T/ref-s$SEED/run.log | cut -c1-300")
      say "the remote job ended without DONE: $(echo "$st" | grep '^job:'); $tail"
      "$TTP" note "t1420: the render of seed $SEED on $A ended without DONE at $(pst) ($(echo "$st" | grep '^job:'), $n forward files). Last lines: $(echo "$tail" | tail -n 6 | tr '\n' '|' | cut -c1-600)" > /dev/null 2>&1
      exit 1
    fi
  fi
  sleep 240
done
say "seed $SEED done on $A: $(echo "$st" | head -1)"
F=$D/ref-$A-s$SEED; mkdir -p "$F"
for try in 1 2 3 4; do
  timeout 3000 rsync -a --partial -e "$SSH" --exclude 'forward*.pt' --exclude 'noise-*.pt' --exclude text-state.pt "$A:$T/ref-s$SEED/" "$F"/ < /dev/null && break
  [ $try = 4 ] && { say "the frames were not fetched (rsync failed four times); they are on $A in $T/ref-s$SEED/frames"; exit 1; }
  sleep 60
done
say "fetched: $(ls "$F/frames" | wc -l) frames in $F"
C=/home/smarton/fasth3/data/t1419/post/clips; twins=()
for a in hfs hfo hfm hfv; do c=$C/$a-ex4s-n107-f8-a-s$SEED-raw.mp4; [ -f "$c" ] && twins+=("$a-s$SEED=$c"); done
REFDIR=$F REFCLIP=$D/post-$A-s$SEED/ref-s$SEED.mp4 OUT=$D/post-$A-s$SEED DIRECT=1 "$E/post1420.sh" "$SEED" "${twins[@]}" >> "$LOG" 2>&1; prc=$?
say "post1420.sh rc $prc: $D/post-$A-s$SEED"
"$TTP" note "t1420: the CPU reference of seed $SEED ended on $A and its frames are on blx04 at $(pst): $F/frames ($(ls "$F/frames" | wc -l) frames); pair inputs beside ${#twins[@]} device twin(s) in $D/post-$A-s$SEED (post1420.sh rc $prc). The read of the rows follows." > /dev/null 2>&1
"$TTP" progress report result --key "bean-s$SEED-frames" "$A seed $SEED: frames on blx04 in $F at $(pst), post rc $prc" > /dev/null 2>&1
"$TTP" obligation progress o569 "CPU reference of seed $SEED: frames on blx04 in $F at $(pst), post rc $prc" --task 1420 > /dev/null 2>&1
timeout 3000 rsync -a --partial -e "$SSH" --include 'forward*.pt' --exclude '*' "$A:$T/ref-s$SEED/" "$F"/ < /dev/null || say "the forward files were not fetched (kept on $A)"
exit $prc
