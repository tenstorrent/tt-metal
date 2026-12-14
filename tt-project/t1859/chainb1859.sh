#!/bin/bash
# chainb1859.sh: pass B of the Flash bf16 bisect (task 1859): the groups inside the blocks again on a larger clip
# (384x640, 39 frames: 2640 picture tokens against 420 in pass A and 28224 at full size), to see whether the ranking
# and the forward-2 amplification hold as the clip grows. Starts when chain A (chain1859.sh) has ended; same cores.
set -u
W=/mnt/raid/smarton/fasth3-t1859
T=/mnt/raid/smarton/fasth3-t1792
J=$W/bin/jobx1859.sh
P=passb
SIZE="384 640 39"
REF=$W/$P/ref
A1=0,3; A2=4,5; A3=6,7
n=0
until [ -e "$W/detach/chain1859.rc" ] || grep -q CHAIN_END "$W/detach/chain1859.log" 2>/dev/null; do
  n=$((n + 1)); [ $n -gt 180 ] && { echo "CHAIN_END chain A did not end within 60 min"; exit 1; }
  sleep 20
done
rows() {
  nice -n 19 taskset -c 0 env -i PATH=/usr/bin:/bin HOME="$W/home" LANG=C.UTF-8 OMP_NUM_THREADS=1 \
    "$T/venv/bin/python" -I -B "$W/bin/cmp1859.py" "$W/$P" > "$W/rows-b.txt.new" 2> "$W/rows-b.err" && mv "$W/rows-b.txt.new" "$W/rows-b.txt"
}
round() {
  local name=$1; shift
  if [ -e "$W/STOP" ]; then echo "CHAIN stop file: round $name and later not begun"; rows; echo CHAIN_END stopped; exit 0; fi
  echo "ROUND $name start $(TZ=America/Los_Angeles date +%H:%M:%S) PST load $(cut -d' ' -f1-3 /proc/loadavg) free_gb $(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)"
  local pids=() bad=0 spec p
  for spec in "$@"; do
    # shellcheck disable=SC2086
    "$J" $P $SIZE $spec &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  rows
  echo "ROUND $name end $(TZ=America/Los_Angeles date +%H:%M:%S) PST bad=$bad rows $(grep -c '^ROW ' "$W/rows-b.txt" 2>/dev/null)"
  return $bad
}
ARM="2 2 --ref-dir $REF --noise-dir $W/noise-b"
round b0 "ref $A1 2 2" "ctl $A2 2 2 --transformer-dtype bfloat16" "r $A3 2 2 --bf16-group r"
if [ ! -e "$REF/forward01.pt" ]; then echo "CHAIN_END no fp32 reference: see $REF/run.log"; exit 1; fi
mkdir -p "$W/noise-b"
cp "$REF/noise-video.pt" "$W/noise-b/video.pt.new" && mv "$W/noise-b/video.pt.new" "$W/noise-b/video.pt"
cp "$REF/noise-audio.pt" "$W/noise-b/audio.pt.new" && mv "$W/noise-b/audio.pt.new" "$W/noise-b/audio.pt"
round b1 "a $A1 $ARM --bf16-group a" "f $A2 $ARM --bf16-group f" "n $A3 $ARM --bf16-group n"
round b2 "c $A1 $ARM --bf16-group c" "ctl $A2 $ARM --transformer-dtype bfloat16" "r $A3 $ARM --bf16-group r"
round b3 "nafcr $A1,$A2,$A3 6 2 --ref-dir $REF --noise-dir $W/noise-b --bf16-group n,a,f,c,r"
echo "CHAIN_END all rounds $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
