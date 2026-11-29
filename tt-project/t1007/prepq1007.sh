#!/bin/bash
# t1007 prep for the rows on Mystic fused at 0.25 (user msg 1613: sulphur serves that file from 11-29), CPU only, safe
# to rerun. Reads sulphur's file /home/sulphur/models/v1/v1tm025.safetensors and its converted weights in sulphur's
# cache (both read only); writes only under /home/smarton/fasth3/data/t1007:
#   fixtures/cases025.json   cases.json plus first_portrait: a 768x1344 first frame for the portrait start-frame cells
#                            (the pipeline stretches the first keyframe to the canvas, and the fixtures are 1344x768):
#                            frame 0 of the portrait reference clip of the same scene and seed (job 275, dense)
#   fixtures/v1tm025.size, v1tm025.digest   the file's bytes and safetensors header hash (policy.py keys defaults by it)
#   tree-<sha12>/            prep1007.sh's snapshot of <commit>
#   dit_cache/minimax-h3/comfy_pruned_v1tm025_<size>_resident_adaln/   links to sulphur's converted weights of the file.
#     Our data folder has no room for a copy of our own (41.5 GB against the 800 G submit limit, 796 G used on 11-28),
#     and a conversion writes for about 510 s: it does not fit a 600 s job beside clips.
#   prepq1007.sh <commit>     exit 0: ready; 4: the file is not whole yet; 5: no converted weights of it yet; else failed
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t1007; R=/home/smarton/fasth3/data/t1007; PY=$G/python_env/bin/python
F=${T1007_025_FILE:-/home/sulphur/models/v1/v1tm025.safetensors}; SC=/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3
OLD=2a0104fd67b0cf40d35db8e38a95b32d8bd422463ae265e2424e1c54d478c383  # the 0.75 file's header hash (policy.py)
P4=$R/out-d80644b84b67/mystic-r2v5-15s-4-portrait
SHA=$(git -C $G rev-parse "${1:?commit}^{commit}")
mkdir -p $R/fixtures $R/tmp
if [ ! -e $R/fixtures/cases025.json ]; then
  $PY - $R/fixtures $P4 <<'PY'
import json, subprocess, sys
from pathlib import Path
from PIL import Image
out, clips = Path(sys.argv[1]), Path(sys.argv[2])
cases = json.loads((out / "cases.json").read_text())
for case in cases:
    clip, png = clips / f"dense_s{case['seed']}.mp4", out / f"{case['ex']}_s{case['seed']}" / "first_portrait.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-frames:v", "1", str(png)], check=True)
    assert Image.open(png).size == (768, 1344), (png, Image.open(png).size)
    case["first_portrait"], case["first_portrait_from"] = str(png), f"{clip} frame 0"
(out / "cases025.json.new").write_text(json.dumps(cases, indent=1))
PY
  mv $R/fixtures/cases025.json.new $R/fixtures/cases025.json
fi
if [ ! -s $F ] || ls $(dirname $F)/.$(basename $F).part.* > /dev/null 2>&1; then
  echo "prepq1007: $F is not whole ($(ls -la $(dirname $F)/.$(basename $F).part.* 2> /dev/null | awk '{printf "%.2f GB so far", $5 / 1e9}'))"; exit 4
fi
size=$(stat -Lc %s $F)
[ "$size" -gt 39000000000 ] && [ "$size" -lt 42000000000 ] || { echo "prepq1007: $F has $size bytes, not a Mystic file"; exit 3; }
digest=$($PY -c "
import hashlib, sys
with open(sys.argv[1], 'rb') as h:
    print(hashlib.sha256(h.read(int.from_bytes(h.read(8), 'little'))).hexdigest())" $F)
[ ${#digest} = 64 ] || { echo "prepq1007: no header hash read"; exit 3; }
[ "$digest" != $OLD ] || { echo "prepq1007: $F carries the 0.75 file's header hash: not the 0.25 fuse"; exit 3; }
echo $size > $R/fixtures/v1tm025.size
printf '%s  %s  %s bytes  read %s\n' $digest $F $size "$(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > $R/fixtures/v1tm025.digest
bash $D/prep1007.sh $SHA
# sulphur's converted weights of the file: the folder its own stem names, else one of the same size written after the
# file arrived (the name it serves the file under is its choice; the cache key is layout, stem and size)
L=$R/dit_cache/minimax-h3/comfy_pruned_v1tm025_${size}_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
if [ ! -e $L/cache_dict.json ]; then
  M=
  for c in $SC/comfy_pruned_v1tm025_${size}_resident_adaln $SC/comfy_pruned_*_${size}_resident_adaln; do
    m=$c/TP4_0_SP8_1_mesh4x8_bf16
    [ -e $m/cache_dict.json ] && [ $m/cache_dict.json -nt $F ] || continue
    M=$m; break
  done
  [ -n "$M" ] || { echo "prepq1007: no converted weights of the $size-byte file under $SC yet"; exit 5; }
  n=$(ls $M | wc -l); new=$(find $M -maxdepth 1 -newermt '-180 seconds' | wc -l)
  [ "$n" -ge 532 ] && [ "$new" = 0 ] || { echo "prepq1007: $M still being written ($n files, $new touched in the last 3 min)"; exit 5; }
  rm -rf $L.new; mkdir -p $L.new
  for f in $M/*; do [ "$(basename $f)" = cache_dict.json ] || ln -sf $f $L.new/; done
  cp $M/cache_dict.json $L.new/cache_dict.json
  mkdir -p $(dirname $L); mv $L.new $L; echo "$M" > $R/fixtures/v1tm025.leaf
fi
echo "prepq1007: ready: $F $size bytes, header hash $digest, converted weights $(cat $R/fixtures/v1tm025.leaf), tree $R/tree-${SHA:0:12}"
