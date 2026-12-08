#!/bin/bash
# dip1466.sh: CPU only (run through harness/bin/fasth3-cpu). The head dip in px (row R1 of RULE.txt, task 1431's
# measure as look1462.py reads it) on the clips the jobs kept (job 733's free and fed of both twins, and the sound
# job's sfed and vfed of Addendum 13): the raw export of each (measure1324's ENC, as
# post1462.sh does) and the rows and frame 0-8 head crops beside the authors' clip. Writes
# /home/smarton/fasth3/data/t1466/dip/rows1462.json and look-head-f0-8.jpg there. No device, no scoring.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; O=/home/smarton/fasth3/data/t1466/out; J=/home/smarton/fasth3/data/t1466/dip
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p $J; args=("cpu-card=/home/smarton/fasth3/private/blur-cardref/clips/cpu-card.mp4")
for n in full-free full-fed srv-free srv-fed full-sfed full-vfed srv-sfed; do
  y=$O/${n%%-*}/$n.yuv
  [ -s $y ] || [ -s $J/$n.mp4 ] || { echo "dip1466: no clip $n"; continue; }  # an export kept outlives its lossless dump
  if [ ! -s $J/$n.mp4 ]; then
    $PY -I - "$y" "$J/$n.mp4" "$P/t1324" <<'PYEOF' || { echo "dip1466: export of $n failed"; continue; }
import os, subprocess, sys
sys.path.insert(0, sys.argv[3])
import measure1324 as m
yuv, mp4 = sys.argv[1], sys.argv[2]
enc = m.ENC.split() if isinstance(m.ENC, str) else list(m.ENC)
subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                "-s", f"{m.W}x{m.H}", "-r", str(m.FPS), "-i", yuv, "-an", *enc, mp4 + ".tmp.mp4"], check=True)
os.replace(mp4 + ".tmp.mp4", mp4)
PYEOF
  fi
  args+=("$n=$J/$n.mp4")
done
$PY -I $P/t1462/look1462.py $J "${args[@]}"
