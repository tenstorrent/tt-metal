#!/bin/bash
# cpujob1870.sh: on yyz2-d26u08, the CONSTRUCTED CPU reference of task 1870: Flash with a first picture, a last
# picture and a reference voice (ex4 prompt, 243 frames at 1344x768, the 6-forward grid, dense attention, float32,
# seed 42, start noise from files made with our device tree's own noise call). Forwards 1 and 2 only: the render
# leaves (exit 75) once STOP_AFTER=2 forwards are saved, so there is no decode.
#   forward00.pt  x, xa = the start rows; v, va = the velocity of forward 1
#   forward01.pt  x, xa = the state after step 1 (the authors' own Euler step on their grid); v, va = forward 2
# This is NOT a run of the authors' release (their code has no first + last picture with a voice): ref1870.py runs
# the official ref2va code and puts the two pictures on the first / last frame by our port's rule. CPU-REF-PLAN.md.
# No chip access, no token. It reads task 1841's environment in place and writes nothing there: the venv
# ($E/venv), the MiniMax-H3 parts ($E/lane) and the Flash reference weights ($E/q), each hashed against our lists
# before the first run. Everything it writes lies under /home/smarton/fasth3-t1870.
# Each forward's state is saved, so a rerun resumes after the last saved one. An owner pauses it with an empty file
# named stop in this folder: the render leaves between two forwards (exit 75).
# From tt-project/t1841/job1841.sh. Environment: CPUS (default 8-31), THREADS (default 24, never more),
# WAIT_LANE (minutes to wait for another render pinned on the same CPUs, default 0), STOP_AFTER (default 2).
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); E=${E1841:-/home/smarton/fasth3-t1841}
STEPS=6; DT=float32; C=flv
OUT=$T/ref-$C-s42; CPUS=${CPUS:-8-31}; THREADS=${THREADS:-24}; STOP_AFTER=${STOP_AFTER:-2}
export PATH=/usr/local/bin:/usr/bin:/bin
say() { echo "[cpujob1870 $(date -u +%FT%TZ)] $*"; }
case $T in /home/smarton/fasth3-t1870) ;; *) say "STOP: this rig runs only from /home/smarton/fasth3-t1870 (on yyz2-d26u08), not $T"; exit 3 ;; esac
# MATCH=R (or D): the one matched forward from the device job's saved state in $T/dump-p1 (ref1870.py --match-dump):
# guards, one forward, its rows against the device's velocities, then the run ends. Its own output folder.
MATCH=${MATCH:-}; MARGS=
if [ -n "$MATCH" ]; then
  case $MATCH in D | R) ;; *) say "STOP: MATCH=$MATCH is not D or R"; exit 2 ;; esac
  [ -s $T/dump-p1/meta.json ] || { say "STOP: $T/dump-p1/meta.json is missing"; exit 2; }
  (cd $T/dump-p1 && sha256sum -c --quiet SHA256SUMS.staged) || { say "STOP: $T/dump-p1 does not hash to SHA256SUMS.staged"; exit 6; }
  C=match-$MATCH; OUT=$T/ref-$C-s42; MARGS="--match-dump $T/dump-p1 --match-arm $MATCH"; STOP_AFTER=1
  mkdir -p $OUT
  [ -e $OUT/matched-forward00.pt ] && { say "already done: $OUT/matched-forward00.pt"; exit 0; }
fi
case $THREADS in '' | *[!0-9]*) say "STOP: THREADS=$THREADS is not a number"; exit 2 ;; esac
[ "$THREADS" -ge 1 ] && [ "$THREADS" -le 24 ] || { say "STOP: THREADS=$THREADS: the order allows 1 to 24"; exit 2; }
case $STOP_AFTER in '' | *[!0-9]*) say "STOP: STOP_AFTER=$STOP_AFTER is not a number"; exit 2 ;; esac
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae"
mkdir -p $T/home $T/run $T/model $T/weights $OUT; cd $T/run
if [ ! -e $T/setup.ok ]; then
  (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files do not hash to the manifest"; exit 3; }
  (cd $T/in && sha256sum -c --quiet SHA256SUMS) || { say "STOP: the inputs do not hash to their list"; exit 3; }
  for f in venv.ok weights.ok setup.ok; do
    [ -e $E/$f ] || { say "STOP: task 1841's environment is not whole: no $E/$f"; exit 4; }
  done
  [ -x $E/venv/bin/python ] || { say "STOP: no $E/venv/bin/python"; exit 4; }
  M=$E/lane/models/minimax-h3; W=$E/q/flash
  (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) > $T/hash-h3.log 2>&1 ||
    { say "STOP: the MiniMax-H3 parts do not hash to our list: $(head -2 $T/hash-h3.log | tr '\n' ' ')"; exit 5; }
  # The weight folder's small code file comes staged in bin/wpy and is checked against the same list.
  (cd $W && grep -v '\.py$' $T/bin/SHA256SUMS.ref2va_bf16 | nice -n 19 sha256sum -c --quiet -) > $T/hash-flash.log 2>&1 &&
    (mkdir -p $T/wchk && rm -rf $T/wchk/ref2va_bf16 && ln -sfn $T/bin/wpy $T/wchk/ref2va_bf16 && cd $T/wchk &&
      grep '\.py$' $T/bin/SHA256SUMS.ref2va_bf16 | sha256sum -c --quiet -) >> $T/hash-flash.log 2>&1 ||
    { say "STOP: the Flash reference weights do not hash to our list: $(head -2 $T/hash-flash.log | tr '\n' ' ')"; exit 5; }
  say "weights: task 1841's copies hash to the lists ($(grep -c . $T/bin/SHA256SUMS.h3-parts) + $(grep -c . $T/bin/SHA256SUMS.ref2va_bf16) files)"
  for c in $PARTS model_index.json; do ln -sfn $M/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  for f in $W/ref2va_bf16/*; do ln -sfn $f $T/weights/; done; cp $T/bin/wpy/*.py $T/weights/
  echo "venv=$E/venv model=$M weights=$W/ref2va_bf16 (links in $T/model and $T/weights, with the staged code file)" > $T/setup.ok
fi
[ "${1:-}" = setup ] && { say "set-up done"; exit 0; }
[ -e $OUT/DONE ] && { say "already done (all forwards and the decode)"; exit 0; }
have=$(ls $OUT/forward??.pt 2>/dev/null | wc -l)
[ "$have" -ge "$STOP_AFTER" ] && { say "already there: $have forwards saved, $STOP_AFTER wanted"; exit 0; }
if [ ! -e $OUT/text-state.pt ]; then
  (cd $T && sha256sum -c --quiet SEED.sha256) || { say "STOP: no text state yet, or it does not hash to SEED.sha256"; exit 6; }
  cp $T/seed/text-state.* $OUT/
fi
[ -e $OUT/text-state.pt ] || { say "STOP: no text state in $T/seed"; exit 6; }
[ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): not starting"; exit 75; }
rm -f $T/stop
# Never two renders on the same CPUs, and 200 GB of memory available. WAIT_LANE=N: instead of leaving, look once a
# minute for up to N minutes until the lane is free (task 1841's render ends there), using no CPU meanwhile.
# The CPUs are compared one by one, so any overlap of pins counts.
cpus() { local IFS=, r; for r in $1; do case $r in *-*) seq "${r%-*}" "${r#*-}" ;; *) echo "$r" ;; esac; done; }
MINE=" $(cpus "$CPUS" | tr '\n' ' ')"
n=0
while :; do
  [ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): not starting"; exit 75; }
  avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  other=$(for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" = "$$" ] && continue
    grep -qaE '(ref|blk)1[0-9][0-9][0-9]\.py' "$d/cmdline" 2>/dev/null || continue
    a=$(taskset -cp "$p" 2>/dev/null | sed 's/.*: //')
    for c in $(cpus "$a"); do case "$MINE" in *" $c "*) echo "$p[$a]"; break ;; esac; done
  done | tr '\n' ' ')
  [ "$avail" -ge 200 ] && [ -z "$other" ] && break
  if [ $n -ge ${WAIT_LANE:-0} ]; then
    [ -n "$other" ] && { say "another render is pinned on CPUs $CPUS ($other): not starting"; exit 75; }
    say "STOP: only ${avail} GB of memory available, the render needs 200"; exit 6
  fi
  [ $n -eq 0 ] && say "waiting up to ${WAIT_LANE} min for the lane: memory available ${avail} GB (needs 200), renders pinned on CPUs $CPUS: ${other:-none}"
  n=$((n + 1)); sleep 60
done
[ $n -gt 0 ] && say "the lane is free after $n min"
# the device job's meta.json, when staged: the layout must hash as the device's, else no forward is run
META=; [ -s $T/dev/meta.json ] && META="--device-meta $T/dev/meta.json"
first=$(cpus "$CPUS" | head -n 1)
say "CPUs $CPUS; CPU $first shares its core with: $(cat /sys/devices/system/cpu/cpu$first/topology/thread_siblings_list 2>/dev/null); 1-min load $(cut -d' ' -f1 /proc/loadavg)"
echo $$ > $OUT/pid; hostname -s > $OUT/node
echo "task 1870 (FastH3): CPU-only render ($C${MATCH:+, one matched forward from the saved device state}, forwards 1 to $STOP_AFTER), CPUs $CPUS, $THREADS threads, nice 19, pid $$, since $(date -u +%FT%TZ). To pause it: touch $T/stop" > $T/CLAIM.txt
setsid nohup env CHIP_STOP=0 bash $T/bin/guard1870.sh $$ $OUT > $T/guard-$C.log 2>&1 < /dev/null &
say "render (leaves after $STOP_AFTER forwards): $DT, the $STEPS-forward grid, CPUs $CPUS, $THREADS threads, nice 19, ${avail} GB available; saved forwards: $have"
# -I: no environment or user site reaches Python; -B: no .pyc is written (task 1841's venv stays as it is)
exec nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  $E/venv/bin/python -I -B $T/bin/ref1870.py flash --steps $STEPS --out $OUT \
  --prompt-file $T/in/prompt.txt --reference $T/in/voice.wav \
  --anchor-first $T/in/first.png --anchor-last $T/in/last.png --reference-image-short-edge 768 \
  --seed 42 --height 768 --width 1344 --num-frames 243 --lift-min-duration \
  --hyperflow-src $T/src-flash/repo/src --model $T/model --weights $T/weights \
  --threads $THREADS --noise-dir $T/noise-s42 --transformer-dtype $DT --block-progress 4 $META $MARGS \
  --yield-cmd "test -e $T/stop || test \$(ls $OUT/forward??.pt 2>/dev/null | wc -l) -ge $STOP_AFTER"
