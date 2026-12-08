#!/bin/bash
# READY1490
# post1490.sh <label>: after task #1490's job, CPU only, through harness/bin/fasth3-cpu (called without it, it runs
# itself through it): per kept arm-C clip (<label>-ex4s-10-f8-2c-s<seed>, seeds 42-47) the record, the lossless frames
# and the sound are copied into the record folder, with the job's renders.jsonl and setup.jsonl, and the raw export made
# (x264 veryfast crf 17 mbtree=0 from the lossless frames, no sharpen: measure1324's ENC, as task 1485's controls); then
# look1490.py (the sheets) and judge1490.py (rows1490.json, rows1490.txt; its print goes to judge1490.out, not to this
# log). One process at a time. No number printed here: the sheets are opened before the rows are read (RULE.txt,
# Addendum 16).
set -o pipefail
LABEL=${1:-v1tp}; P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1490
case "$(readlink /proc/$$/fd/8 2>/dev/null)" in
  */state/fasth3-score/cpu.t*) ;;
  *) [ -n "$T1490_POST_CPU" ] || exec env T1490_POST_CPU=1 $P/harness/bin/fasth3-cpu bash $D/post1490.sh "$@" ;;
esac
O=/home/smarton/fasth3/data/t1490/out/$LABEL; J=/home/smarton/fasth3/private/head-dip/t1490/job
CTL=/home/smarton/fasth3/private/head-dip/t1485/job  # as served: task 1485 job 001, tree 1159a1ab1349
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p $J; args=(); kept=0
for seed in 42 43 44 45 46 47; do
  n=$LABEL-ex4s-10-f8-2c-s$seed
  [ -s $O/$n.yuv ] && [ -s $O/$n.json ] || { echo "post1490: no kept clip $n"; continue; }
  for x in yuv json aud.npy; do
    [ -s $O/$n.$x ] || continue
    if [ ! -s $J/$n.$x ] || [ $O/$n.$x -nt $J/$n.$x ]; then
      cp -p $O/$n.$x $J/.$n.$x.tmp && mv -f $J/.$n.$x.tmp $J/$n.$x || { echo "post1490: copy of $n.$x failed"; continue 2; }
    fi
  done
  if [ ! -s $J/$n.mp4 ] || [ $J/$n.yuv -nt $J/$n.mp4 ]; then
    $PY -I -B - "$J/$n.yuv" "$J/$n.mp4" "$P/t1324" <<'PYEOF' || { echo "post1490: export of $n failed"; continue; }
import subprocess, sys
sys.path.insert(0, sys.argv[3])
import measure1324 as m
yuv, mp4 = sys.argv[1], sys.argv[2]
enc = m.ENC.split() if isinstance(m.ENC, str) else list(m.ENC)
subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                "-s", f"{m.W}x{m.H}", "-r", str(m.FPS), "-i", yuv, "-an", *enc, mp4 + ".tmp.mp4"], check=True)
import os
os.replace(mp4 + ".tmp.mp4", mp4)
PYEOF
  fi
  args+=("C-s$seed=$J/$n.mp4=$J/$n.yuv"); kept=$((kept + 1))
done
for x in renders.jsonl setup.jsonl; do
  [ -s $O/$x ] && { cp -p $O/$x $J/.$x.tmp && mv -f $J/.$x.tmp $J/$x || echo "post1490: copy of $x failed"; }
done
[ $kept -gt 0 ] || { echo "post1490: nothing kept yet"; exit 0; }
for seed in 42 43 44; do
  c=$CTL/v1tp-ex4s-10-f8-2p-s$seed.mp4
  if [ -s $c ]; then args+=("served-s$seed=$c"); else echo "post1490: no control clip $c"; fi
done
$PY -I -B $D/look1490.py $J "${args[@]}" || echo "post1490: look1490 rc $?"
$PY -I -B $D/judge1490.py $J "${args[@]}" > $J/.judge1490.out 2>&1; rc=$?
mv -f $J/.judge1490.out $J/judge1490.out
echo "post1490: $kept arm-C clips; judge1490 rc $rc, rows in $J/rows1490.txt and rows1490.json, its print in" \
     "$J/judge1490.out (open $J/look-head-f0-8.jpg and $J/look-fur-3x.jpg first)"
