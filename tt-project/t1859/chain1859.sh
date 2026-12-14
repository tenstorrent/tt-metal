#!/bin/bash
# chain1859.sh: the rounds of the Flash bf16 bisect (task 1859) on yyz2-c21u08, three arms side by side on the free
# cores 0, 3-7 (1 and 2 are wekanode's, 8-31 task 1792's renders), nice 19. Each arm resumes from its saved forwards.
# A file $W/STOP ends the chain before the next round (the stop rule of the spec).
set -u
W=/mnt/raid/smarton/fasth3-t1859
T=/mnt/raid/smarton/fasth3-t1792
J=$W/bin/job1859.sh
REF=$W/out/ref
A1=0,3; A2=4,5; A3=6,7
rows() {
  nice -n 19 taskset -c 0 env -i PATH=/usr/bin:/bin HOME="$W/home" LANG=C.UTF-8 OMP_NUM_THREADS=1 \
    "$T/venv/bin/python" -I -B "$W/bin/cmp1859.py" "$W/out" > "$W/rows.txt.new" 2> "$W/rows.err" && mv "$W/rows.txt.new" "$W/rows.txt"
}
round() {
  local name=$1; shift
  if [ -e "$W/STOP" ]; then echo "CHAIN stop file: round $name and later not begun"; rows; echo CHAIN_END stopped; exit 0; fi
  echo "ROUND $name start $(TZ=America/Los_Angeles date +%H:%M:%S) PST load $(cut -d' ' -f1-3 /proc/loadavg) free_gb $(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)"
  local pids=() bad=0 spec p
  for spec in "$@"; do
    # shellcheck disable=SC2086
    "$J" $spec &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  rows
  echo "ROUND $name end $(TZ=America/Los_Angeles date +%H:%M:%S) PST bad=$bad rows $(grep -c '^ROW ' "$W/rows.txt" 2>/dev/null)"
  return $bad
}
ARM="2 2 --ref-dir $REF --noise-dir $W/noise"
round 0 "ref $A1 2 2" "none $A2 2 2 --bf16-group none" "ctl $A3 2 2 --transformer-dtype bfloat16"
if [ ! -e "$REF/forward01.pt" ]; then echo "CHAIN_END no fp32 reference: see $REF/run.log"; exit 1; fi
mkdir -p "$W/noise"
cp "$REF/noise-video.pt" "$W/noise/video.pt.new" && mv "$W/noise/video.pt.new" "$W/noise/video.pt"
cp "$REF/noise-audio.pt" "$W/noise/audio.pt.new" && mv "$W/noise/audio.pt.new" "$W/noise/audio.pt"
round 1 "a $A1 $ARM --bf16-group a" "f $A2 $ARM --bf16-group f" "n $A3 $ARM --bf16-group n"
round 2 "c $A1 $ARM --bf16-group c" "r $A2 $ARM --bf16-group r" "t $A3 $ARM --bf16-group t"
round 3 "p $A1 $ARM --bf16-group p" "i $A2 $ARM --bf16-group i" "ctl $A3 $ARM --transformer-dtype bfloat16"
round 4 "nr $A1 $ARM --bf16-group nr" "nm $A2 $ARM --bf16-group nm" "no $A3 $ARM --bf16-group no"
round 5 "nafcr $A1,$A2,$A3 6 2 --ref-dir $REF --noise-dir $W/noise --bf16-group n,a,f,c,r"
echo "CHAIN_END all rounds $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
