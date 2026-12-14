#!/bin/bash
# jobx1859.sh PASS H W FRAMES ARM CPUS THREADS STOP [wrapper options...]: job1859.sh with the clip size as arguments; outputs under $W/$PASS/$ARM.
# One arm of the Flash bf16 bisect (task 1859): the authors' code on CPU, a small clip (192x320, 22 frames, 4 steps,
# seed 42), ended after STOP forwards with no decode. Runs on yyz2-c21u08. Task 1792's rig is read only.
set -u
PASS=$1; H=$2; WD=$3; FRAMES=$4; ARM=$5; CPUS=$6; THREADS=$7; STOP=$8; shift 8
T=/mnt/raid/smarton/fasth3-t1792
W=/mnt/raid/smarton/fasth3-t1859
OUT=$W/$PASS/$ARM
mkdir -p "$OUT" "$W/home"
want_onref=0
case " $* " in *" --ref-dir "*) want_onref=1 ;; esac
if [ -e "$OUT/STOPPED" ] && { [ $want_onref = 0 ] || [ -e "$OUT/onref-forward01.pt" ]; }; then
  echo "ARM $ARM: on disk already"
  exit 0
fi
cp "$T/seed/text/text-state.pt" "$T/seed/text/text-state.json" "$OUT/"
t0=$(date +%s)
nice -n 19 taskset -c "$CPUS" env -i PATH=/usr/bin:/bin HOME="$W/home" LANG=C.UTF-8 \
  OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  "$T/venv/bin/python" -I -B "$W/bin/ref1859.py" flash --steps 4 --out "$OUT" \
  --prompt-file "$T/in/st1-prompt.txt" --seed 42 --height "$H" --width "$WD" --num-frames "$FRAMES" --lift-min-duration \
  --hyperflow-src "$T/src-flash/repo/src" --model "$T/model" --weights "$T/weights" \
  --threads "$THREADS" --stop-after "$STOP" "$@" >> "$OUT/run.log" 2>&1
rc=$?
echo "ARM $ARM rc $rc seconds $(( $(date +%s) - t0 )) cpus $CPUS threads $THREADS load $(cut -d' ' -f1-3 /proc/loadavg)"
exit $rc
