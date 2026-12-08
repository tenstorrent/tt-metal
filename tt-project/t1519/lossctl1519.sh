#!/bin/bash
# lossctl1519.sh <seed>...: second control for the background-stability rows. The device's I420 frames are
# wrapped lossless (x264 qp 0, chroma kept) and measured with the same tool, so no lossy export stands between
# the frames and the measure: a key-on / key-off gap that stays here is the gain's own (chroma read as grey
# through the BGR conversion), and one that goes was the export's.
set -o pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
X=${T1519_OUT:-/home/smarton/fasth3/private/erosmax-colour/t1519}; C=$X/control; mkdir -p $C
D=${T1519_DATA:-/home/smarton/fasth3/data/t1519/out/v1tp}
CPU=tt-project/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
for s in "$@"; do for a in po 2p; do
  n=v1tp-ex2s-10-f8-$a-s$s; [ -e $D/$n.yuv ] || { echo "MISSING $n.yuv; skipped"; continue; }
  [ -e $C/$n-lossless.mp4 ] || { $CPU ffmpeg -nostdin -v error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i $D/$n.yuv \
    -c:v libx264 -qp 0 -preset veryfast -pix_fmt yuv420p -threads 4 $C/$n-lossless.tmp.mp4 && mv $C/$n-lossless.tmp.mp4 $C/$n-lossless.mp4; } || exit 1
  grep -q "\"$n-lossless\"" $C/bgstab-lossless.jsonl 2>/dev/null || $CPU $PY tt-project/t990/bgstab.py --one $C/$n-lossless.mp4 \
    --out $C/bgstab-lossless.jsonl --viz $C/viz > $C/$n-lossless.log 2>&1 || { echo "bgstab failed on $n: $(tail -1 $C/$n-lossless.log)"; exit 1; }
done; done
$PY - $C/bgstab-lossless.jsonl <<'PY'
import json, sys
for l in open(sys.argv[1]):
    d = json.loads(l)
    print("LOSSCTL", d.get("label"), "swim_mean", d.get("swim_mean"), "swim_p95", d.get("swim_p95"), "static_frac", d.get("static_frac"), "cam_px", d.get("cam_px"))
PY
