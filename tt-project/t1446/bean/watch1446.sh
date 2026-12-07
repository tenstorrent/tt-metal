#!/bin/bash
# task 1446: watches one seed's HyperFlow Flash CPU reference render on a Beanfield box (the job ttp detach --remote
# started there as bean-s<SEED>): a result row per forward kept, one projected note from the block rows, the RATE note
# after the first forward, and at the end the lossless frames fetched to blx04 and post1446.sh run beside the device
# twins named in /home/smarton/fasth3/data/t1446/twins-s<SEED>.list (lines NAME=CLIP.mp4; none: the reference alone).
# Safe to rerun from the start: what it has posted is kept in a state file. From tt-project/t1420/bean/watch1420.sh.
#   watch1446.sh ALIAS SEED [FOLDER on the box]     (ttp detach beanw-s<SEED> --resumable --idle-ok ... -- bash watch1446.sh ALIAS SEED)
set -u
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1446; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1446
A=${1:?ssh alias}; SEED=${2:?seed}; T=${3:-/home/smarton/fasth3-ref1446}; THREADS=${THREADS:-28}; CPUS=${CPUS:-4-31}  # for the notes only
NF=6
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"; LOG=$D/bean-$A-s$SEED.log; ST=$D/bean-$A-s$SEED.state
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
pst() { TZ=America/Los_Angeles date +"%H:%M PST %m-%d"; }
pst_at() { TZ=America/Los_Angeles date -d "@$1" +"%H:%M PST %m-%d"; }
rsh() { timeout 90 $SSH "$A" "$1" < /dev/null; }
field() { echo "$1" | grep -o "$2=[^ ]*" | head -1 | cut -d= -f2; }
num() { echo "$1" | grep -o "\"$2\": [0-9.]*" | head -1 | grep -o '[0-9.]*$'; }
what="authors' code (Video-Rebirth/hyperflow-h3-flash dc67ea77de77, weights fl2va_bf16) on host CPU, float32, dense attention, HyperFlow Flash $NF forwards, 107 frames 1344x768, hedgehog ex4 start picture, seed $SEED"
[ -n "${WHAT:-}" ] && what=$WHAT  # another request (gotrack1446.sh); RTAG goes into the RATE notes, POST is the post step
proj=0; meas=0; seen=-1; dead=0
[ -f "$ST" ] && . "$ST"
keep() { printf 'proj=%s; meas=%s; seen=%s\n' $proj $meas $seen > "$ST.tmp" && mv "$ST.tmp" "$ST"; }
mkdir -p "$D"
while :; do
  st=$(rsh "bash $T/bin/status1446.sh $SEED") || { sleep 240; continue; }
  n=$(field "$st" fwd); n=${n:-0}
  [ "$seen" = -1 ] && seen=0
  while [ "$seen" -lt "$n" ]; do
    seen=$((seen + 1))
    "$TTP" progress report result --key "flash-bean-s$SEED-f$seen" "$A seed $SEED: forward $seen of $NF kept at $(pst)" > /dev/null 2>&1
  done
  first=$(echo "$st" | grep '^fwd:' | grep -o 'forward [0-9]*: [0-9.]* min' | head -1)  # the first forward computed on this box
  m=$(echo "$first" | grep -o '[0-9.]* min' | cut -d' ' -f1)
  blk=$(echo "$st" | grep '^blk:'); bf=$(num "$blk" forward); b=$(num "$blk" block); nb=$(num "$blk" blocks); s=$(num "$blk" seconds)
  if [ $meas = 0 ] && [ -n "$first" ] && [ -n "$m" ]; then
    meas=1; left=$((NF - n)); [ $left -lt 0 ] && left=0
    eq=$(echo "$st" | grep -c -E 'noise .*equal')
    end=$(awk -v m="$m" -v l="$left" -v now="$(date +%s)" 'BEGIN { printf "%d", now + m * 60 * l }')
    sec=$(awk -v m="$m" 'BEGIN { printf "%.0f", m * 60 }')
    "$TTP" note "RATE: flash-cpu ${RTAG:+$RTAG }$A $sec s a forward (measured: $first), read at $(pst). Host $A ($(field "$st" node)), $THREADS threads on CPUs $CPUS; $what; $n of $NF forwards kept. Estimate, not a measurement: the last forward ends about $(pst_at "$end"), the decode and the frames follow within about 15 min, then the fetch to blx04 and the rows. Log: $LOG" > /dev/null 2>&1
    "$TTP" obligation progress o569 "Flash CPU reference, $A seed $SEED: $first ($sec s a forward), $n of $NF forwards kept at $(pst); last forward expected about $(pst_at "$end")" --task 1446 > /dev/null 2>&1
    say "rate note: $first; $n kept; noise-equal lines seen $eq"
  fi
  if [ $proj = 0 ] && [ $meas = 0 ] && [ -n "$b" ] && [ "$b" -ge 8 ]; then
    proj=1
    pm=$(awk -v s="$s" -v b="$b" -v n="$nb" 'BEGIN { printf "%.0f", s * n / b / 60 }')
    ph=$(awk -v s="$s" -v b="$b" -v n="$nb" -v f="$NF" 'BEGIN { printf "%.1f", s * n / b * f / 3600 }')
    "$TTP" note "RATE (projected, an estimate: the first forward still runs): flash-cpu ${RTAG:+$RTAG }$A at $(pst): forward $bf, block $b of $nb after $s s, so a forward takes about $pm min and $NF forwards about $ph h. Host $A, $THREADS threads on CPUs $CPUS; $what. The measured RATE note follows after forward 1." > /dev/null 2>&1
    say "rate note (projected): forward $bf block $b/$nb at $s s"
  fi
  keep
  [ "$(field "$st" done)" = 1 ] && break
  if echo "$st" | grep -q '^job: [0-9]'; then  # the remote job wrote its exit code and DONE is not there
    dead=$((dead + 1))
    if [ $dead -ge 2 ]; then
      tail=$(rsh "J=\$(ls -d $T/detach* | sort | tail -n 1); tail -n 20 \$J/bean-s$SEED.log | cut -c1-200; echo FIRST-ERROR:; grep -n -m 1 -E 'error|Error|FAILED|Traceback|refus|STOP|make room|yield' \$J/bean-s$SEED.log $T/ref-s$SEED/run.log $T/guard-s$SEED.log | cut -c1-300")
      say "the remote job ended without DONE: $(echo "$st" | grep '^job:'); $tail"
      "$TTP" note "t1446: the Flash CPU render of seed $SEED on $A ended without DONE at $(pst) ($(echo "$st" | grep '^job:'), $n of $NF forward files kept; exit 75 means it made room at a saved forward). Last lines: $(echo "$tail" | tail -n 6 | tr '\n' '|' | cut -c1-600)" > /dev/null 2>&1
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
twins=()
if [ -r "$D/twins-s$SEED.list" ]; then
  while IFS= read -r l; do c=${l#*=}; [ -n "$l" ] && [ -f "$c" ] && twins+=("$l"); done < "$D/twins-s$SEED.list"
fi
REFDIR=$F REFCLIP=$D/post-$A-s$SEED/ref-s$SEED.mp4 OUT=$D/post-$A-s$SEED DIRECT=1 "${POST:-$E/post1446.sh}" "$SEED" ${twins[@]+"${twins[@]}"} >> "$LOG" 2>&1; prc=$?
say "post step rc $prc: $D/post-$A-s$SEED"
"$TTP" note "t1446: the Flash CPU reference of seed $SEED ended on $A and its frames are on blx04 at $(pst): $F/frames ($(ls "$F/frames" | wc -l) frames); pair inputs beside ${#twins[@]} device twin(s) in $D/post-$A-s$SEED (post1446.sh rc $prc). The read of the rows follows." > /dev/null 2>&1
"$TTP" progress report result --key "flash-bean-s$SEED-frames" "$A seed $SEED: frames on blx04 in $F at $(pst), post rc $prc" > /dev/null 2>&1
"$TTP" obligation progress o569 "Flash CPU reference of seed $SEED: frames on blx04 in $F at $(pst), post rc $prc" --task 1446 > /dev/null 2>&1
timeout 3000 rsync -a --partial -e "$SSH" --include 'forward*.pt' --include final-latents.pt --exclude '*' "$A:$T/ref-s$SEED/" "$F"/ < /dev/null || say "the forward files were not fetched (kept on $A)"
exit $prc
