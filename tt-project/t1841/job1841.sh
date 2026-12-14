#!/bin/bash
# job1841.sh: on yyz2-d30u08 (arm B) and yyz2-d35u02 (arm A, started by up35-1841.sh): the authors' HyperFlow Flash
# code on host CPUs for task 1841: Flash with a reference
# voice as task 1808's arm a2 ran it on our port (workflow ref2va, references first.png as a plain picture and
# voice.wav, the stripped prompt, 243 frames at 1344x768, 6 forwards, dense attention as they ship it, float32,
# seed 42, start noise from files made with our device tree's own noise calls). No chip access. Each forward's
# state is saved (forwardNN.pt), so a rerun resumes after the last saved one. An owner pauses it with an empty file
# named stop in this folder: the render leaves between two forwards (exit 75).
# Two arms, by C in the environment (22:30 PST 12-13, after the first render stopped on the shape of the picture's noise):
#   voice     the authors' code as released: the picture reference at their 2048 short edge (3584x2048, 7168 rows);
#             its noise is their own seeded draw (--noise-own condition), video and sound noise from our files.
#   voice768  the picture reference kept at 1344x768 (reference_image_short_edge 768), the size our port's served
#             mode `match` gives it (1008 rows): all three noise files are ours; the like-for-like forward compare.
# STOP_AFTER=N: the render leaves (exit 75) once N forwards are saved.
# From task 1792's job1792.sh. Weights and model parts are read in place (the lane's and task 1793's copies), each
# hashed against our lists before the first run.
set -uo pipefail
C=${C:-voice}
case $C in
voice) ARM="--noise-own condition"; SEED=SEED.sha256 ;;
voice768) ARM="--reference-image-short-edge 768"; SEED=SEED-voice768.sha256 ;;
*) echo "job1841: no arm named $C"; exit 2 ;;
esac
T=$(cd "$(dirname "$0")/.." && pwd); STEPS=${STEPS:-6}; DT=float32
OUT=$T/ref-$C-s42; CPUS=${CPUS:-32-55}; THREADS=${THREADS:-24}
L=${LANE:-/mnt/raid/smarton/fasth3-d30u08}; Q=${Q1793:-/mnt/raid/smarton/fasth3-t1793}
export PATH=/usr/local/bin:/usr/bin:/bin
say() { echo "[job1841 $C $(date -u +%FT%TZ)] $*"; }
# /home/smarton/fasth3-t1841 is the folder on yyz2-d26u08 (its rule, message id 5096: venv and caches under the home
# folder, not /mnt/raid); upd26-1841.sh starts the job there.
case $T in /mnt/raid/smarton/fasth3-t1841 | /home/smarton/fasth3-t1841) ;; *) say "STOP: this rig runs only from /mnt/raid/smarton/fasth3-t1841 (on yyz2-d26u08: /home/smarton/fasth3-t1841), not $T"; exit 3 ;; esac
# Arm A moved to another box (the coordinator's 23:00 PST 12-13 update): where the marker file voice-elsewhere lies,
# the chain's arm A does nothing. Remove the marker to run arm A here after all.
[ "$C" = voice ] && [ -e $T/voice-elsewhere ] && { say "arm A runs on another box ($(head -c 200 $T/voice-elsewhere | tr '\n' ' ')): nothing to do here"; exit 0; }
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae"
mkdir -p $T/home $T/run $T/model $OUT; cd $T/run
if [ ! -e $T/setup.ok ]; then
  (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files do not hash to the manifest"; exit 3; }
  if [ ! -e $T/venv.ok ]; then
    UV=$(command -v uv || true); [ -n "$UV" ] || { say "STOP: no uv on this box"; exit 4; }
    export UV_CACHE_DIR=$T/uv-cache UV_PYTHON_INSTALL_DIR=$T/uv-python
    rm -rf $T/venv; PYV=3.10; [ -x /usr/bin/python3.10 ] && PYV=/usr/bin/python3.10
    nice -n 19 $UV venv --python $PYV $T/venv > $T/venv.log 2>&1 &&
      nice -n 19 $UV pip install --python $T/venv/bin/python --no-deps --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cpu -r $T/bin/requirements-ref.txt >> $T/venv.log 2>&1 ||
      { say "STOP: the Python environment did not build: $(tail -2 $T/venv.log | tr '\n' ' ' | cut -c1-300)"; exit 4; }
    touch $T/venv.ok; say "venv built"
  fi
  M=$L/models/minimax-h3; W=$Q/flash
  (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) > $T/hash-h3.log 2>&1 ||
    { say "STOP: the lane's MiniMax-H3 parts do not hash to our list: $(head -2 $T/hash-h3.log | tr '\n' ' ')"; exit 5; }
  # The box's copy (task 1793's, made for our port) has the weight files but not the folder's small code file: that
  # one comes staged in bin/wpy and is checked against the same list.
  (cd $W && grep -v '\.py$' $T/bin/SHA256SUMS.ref2va_bf16 | nice -n 19 sha256sum -c --quiet -) > $T/hash-flash.log 2>&1 &&
    (mkdir -p $T/wchk && rm -rf $T/wchk/ref2va_bf16 && ln -sfn $T/bin/wpy $T/wchk/ref2va_bf16 && cd $T/wchk &&
      grep '\.py$' $T/bin/SHA256SUMS.ref2va_bf16 | sha256sum -c --quiet -) >> $T/hash-flash.log 2>&1 ||
    { say "STOP: the Flash reference weights do not hash to our list: $(head -2 $T/hash-flash.log | tr '\n' ' ')"; exit 5; }
  (cd $Q/in/voice && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.in-voice) > $T/hash-in.log 2>&1 ||
    { say "STOP: our port's inputs on this box do not hash to the staged ones: $(head -2 $T/hash-in.log | tr '\n' ' ')"; exit 5; }
  say "weights: the box's copies hash to the lists ($(grep -c . $T/bin/SHA256SUMS.h3-parts) + $(grep -c . $T/bin/SHA256SUMS.ref2va_bf16) files); inputs equal to our port's"
  for c in $PARTS model_index.json; do ln -sfn $M/$c $T/model/$c; done
  cp $T/bin/modular_model_index.json $T/model/
  mkdir -p $T/weights; for f in $W/ref2va_bf16/*; do ln -sfn $f $T/weights/; done; cp $T/bin/wpy/*.py $T/weights/
  echo "model=$M weights=$W/ref2va_bf16 (links in $T/weights, with the staged code file)" > $T/setup.ok
fi
[ "${1:-}" = setup ] && { say "set-up done"; exit 0; }
[ -e $OUT/DONE ] && { say "already done"; exit 0; }
if [ ! -e $OUT/text-state.pt ]; then
  (cd $T && sha256sum -c --quiet $SEED) || { say "STOP: no text state yet, or it does not hash to $SEED"; exit 6; }
  cp $T/seed/$C/text-state.* $OUT/
fi
[ -e $OUT/text-state.pt ] || { say "STOP: no text state in $T/seed/$C"; exit 6; }
[ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): not starting"; exit 75; }
rm -f $T/stop
# Never two renders on the same CPUs, and 200 GB of memory available. WAIT_LANE=N: instead of leaving, look once a
# minute for up to N minutes until the lane is free (a render of another task ends there), using no CPU meanwhile.
# The CPUs are compared one by one (CPUS=8-31 on yyz2-c21u08, 32-55 elsewhere), so any overlap of pins counts.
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
echo $$ > $OUT/pid; hostname -s > $OUT/node
# The chip of this box is used by the brokered device jobs and Quad's secondary run; the 21:10 PST 12-13 update of
# the coordinator opens CPUs 32-55 to this CPU-only render beside them, so the guard only logs chip holders.
export CHIP_STOP=${CHIP_STOP:-0}
echo "task 1841 (FastH3): CPU-only render ($C), CPUs $CPUS, $THREADS threads, nice 19, pid $$, since $(date -u +%FT%TZ). To pause it: touch $T/stop" > $T/CLAIM.txt
setsid nohup env CHIP_STOP=$CHIP_STOP bash $T/bin/guard1841.sh $$ $OUT > $T/guard-$C.log 2>&1 < /dev/null &
say "render ($ARM; leaves after ${STOP_AFTER:-all} forwards): $DT, $STEPS forwards, CPUs $CPUS, $THREADS threads, nice 19, ${avail} GB available; saved forwards: $(ls $OUT/forward??.pt 2>/dev/null | wc -l)"
exec nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  $T/venv/bin/python -I $T/bin/ref1841.py flash --steps $STEPS --out $OUT \
  --prompt-file $T/in/voice/prompt.txt --reference $T/in/voice/first.png --reference $T/in/voice/voice.wav \
  --seed 42 --height 768 --width 1344 --num-frames 243 --lift-min-duration \
  --hyperflow-src $T/src-flash/repo/src --model $T/model --weights $T/weights \
  --threads $THREADS --noise-dir $T/noise-voice-s42 $ARM --transformer-dtype $DT --block-progress 4 \
  --yield-cmd "test -e $T/stop || test \$(ls $OUT/forward??.pt 2>/dev/null | wc -l) -ge ${STOP_AFTER:-99}"
