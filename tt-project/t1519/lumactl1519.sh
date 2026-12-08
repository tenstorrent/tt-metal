#!/bin/bash
# lumactl1519.sh <seed>...: control for the background-stability rows. The measure reads grey made from the
# export's BGR, which mixes chroma in. Here each export's luma plane alone (chroma 128, lossless) is measured,
# so a key-on / key-off gap that stays is the encoder's, and one that goes is chroma read as grey.
set -o pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
X=${T1519_OUT:-/home/smarton/fasth3/private/erosmax-colour/t1519}; C=$X/control; mkdir -p $C
CPU=tt-project/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
for s in "$@"; do for a in po 2p; do
  n=v1tp-ex2s-10-f8-$a-s$s; [ -e $X/clips/$n.mp4 ] || { echo "MISSING $n.mp4; skipped"; continue; }
  [ -e $C/$n-luma.mp4 ] || { $CPU ffmpeg -v error -y -threads 4 -i $X/clips/$n.mp4 -vf "extractplanes=y,format=gray,format=yuv420p" \
    -c:v libx264 -qp 0 -preset veryfast -threads 4 $C/$n-luma.tmp.mp4 && mv $C/$n-luma.tmp.mp4 $C/$n-luma.mp4; } || exit 1
  grep -q "\"$n-luma\"" $C/bgstab-luma.jsonl 2>/dev/null || $CPU $PY tt-project/t990/bgstab.py --one $C/$n-luma.mp4 \
    --out $C/bgstab-luma.jsonl --viz $C/viz > $C/$n.log 2>&1 || { echo "bgstab failed on $n: $(tail -1 $C/$n.log)"; exit 1; }
done; done
$PY - $C/bgstab-luma.jsonl <<'PY'
import json, sys
for l in open(sys.argv[1]):
    d = json.loads(l)
    print("LUMACTL", d.get("label"), "swim_mean", d.get("swim_mean"), "swim_p95", d.get("swim_p95"), "static_frac", d.get("static_frac"), "cam_px", d.get("cam_px"))
PY
