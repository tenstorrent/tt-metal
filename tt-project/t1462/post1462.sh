#!/bin/bash
# READY1462
# post1462.sh <label>: after task #1462's job, CPU only (the chain runs it through harness/bin/fasth3-cpu): the raw
# export of each kept clip (x264 veryfast crf 17 mbtree=0 from the lossless frames, no sharpen: measure1324's ENC) and
# the head rows and frame 0-8 crops of look1462.py (task 1431's measure R1), into the record folder. No note from
# here: the crops are opened before the numbers are read (RULE.txt, Addendum 10).
set -o pipefail
LABEL=${1:-v1tp}; P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1462
O=/home/smarton/fasth3/data/t1462/out/$LABEL; J=/home/smarton/fasth3/private/head-dip/t1462/job
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p $J; args=()
for tok in 2p-s44:S44 2x-s44:K44 2p-s43:S43 2x-s43:K43; do
  n=$LABEL-ex4s-10-f8-${tok%%:*}; tag=${tok##*:}
  [ -s $O/$n.yuv ] && [ -s $O/$n.json ] || { echo "post1462: no kept clip $n"; continue; }
  if [ ! -s $J/$n.mp4 ] || [ $O/$n.yuv -nt $J/$n.mp4 ]; then
    $PY -I - "$O/$n.yuv" "$J/$n.mp4" "$P/t1324" <<'PYEOF' || { echo "post1462: export of $n failed"; continue; }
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
  args+=("$tag=$J/$n.mp4")
done
[ ${#args[@]} -gt 0 ] || { echo "post1462: nothing kept yet"; exit 0; }
$PY -I $D/look1462.py $J "${args[@]}"
