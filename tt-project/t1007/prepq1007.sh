#!/bin/bash
# t1007 prep for the rows on Mystic fused at 0.25 (user msg 1613: sulphur serves that file from 11-29), CPU only, safe
# to rerun. Reads sulphur's file /home/sulphur/models/v1/v1tm025.safetensors (read only) and writes only under
# /home/smarton/fasth3/data/t1007 and /home/smarton/fasth3/data/shared/v1tm025:
#   fixtures/cases025.json   cases.json plus first_portrait: a 768x1344 first frame for the portrait start-frame cells
#                            (the pipeline stretches the first keyframe to the canvas, and the fixtures are 1344x768):
#                            frame 0 of the portrait reference clip of the same scene and seed (job 275, dense)
#   fixtures/v1tm025.size, v1tm025.digest, v1tm025.sha256   the file's bytes, safetensors header hash (policy.py keys
#                            defaults by it) and whole-file sha256 (hashed once per size and mtime, through fasth3-cpu)
#   tree-<sha12>/            prep1007.sh's snapshot of <commit>
#   dit_cache/minimax-h3/comfy_pruned_v1tm025_<size>_resident_adaln   where the jobs read the file's converted weights:
#     links to sulphur's converted folder if its cache has one; else a link to the one copy we convert ourselves
#     (coordinator update 23:05 PST 11-28: sulphur's folder reaches blx04 last), which task 997 reads too:
#     /home/smarton/fasth3/data/shared/v1tm025/comfy_pruned_v1tm025_<size>_resident_adaln, written by the chain's first
#     job (label qconv, run1007.sh) under flock /home/smarton/fasth3/data/shared/v1tm025.lock, CONVERTED.ok last.
#   prepq1007.sh <commit>     exit 0: ready (the last line says whether a conversion is still to run); 4: the file is
#                             not whole yet; else failed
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
# whole: the final name is there with the bytes and the sha256 sulphur's rollout gives for it
WANT_SIZE=${T1007_025_SIZE:-40222982784}; WANT_SHA=${T1007_025_SHA:-947beb869c9dc680c3e50d4fb67d10c36c46eae79052d985af992b939b95a421}
SH=/home/smarton/fasth3/data/shared/v1tm025; LEAFN=TP4_0_SP8_1_mesh4x8_bf16
part=$(ls -la $(dirname $F)/.$(basename $F).part* 2> /dev/null | awk '{printf "%.2f GB so far", $5 / 1e9; exit}' || true)
[ -s $F ] || { echo "prepq1007: $F is not whole (${part:-no partial file yet})"; exit 4; }
size=$(stat -Lc %s $F); mtime=$(stat -Lc %Y $F)
if [ "$size" != $WANT_SIZE ]; then
  [ $(($(date +%s) - mtime)) -ge 600 ] || { echo "prepq1007: $F is not whole ($size of $WANT_SIZE bytes so far)"; exit 4; }
  echo "prepq1007: $F has $size bytes, not $WANT_SIZE, and has not changed for 10 min"; exit 3
fi
if [ "$(cat $R/fixtures/v1tm025.sha256 2> /dev/null)" != "$WANT_SHA $size $mtime" ]; then
  sha=$($G/tt-project/harness/bin/fasth3-cpu sha256sum $F | cut -d' ' -f1)
  if [ "$sha" != $WANT_SHA ]; then
    [ $(($(date +%s) - mtime)) -ge 600 ] || { echo "prepq1007: $F is not whole (sha256 ${sha:0:12} so far, not ${WANT_SHA:0:12})"; exit 4; }
    echo "prepq1007: $F has sha256 $sha, not $WANT_SHA"; exit 3
  fi
  echo "$sha $size $mtime" > $R/fixtures/v1tm025.sha256
fi
digest=$($PY -c "
import hashlib, sys
with open(sys.argv[1], 'rb') as h:
    print(hashlib.sha256(h.read(int.from_bytes(h.read(8), 'little'))).hexdigest())" $F)
[ ${#digest} = 64 ] || { echo "prepq1007: no header hash read"; exit 3; }
[ "$digest" != $OLD ] || { echo "prepq1007: $F carries the 0.75 file's header hash: not the 0.25 fuse"; exit 3; }
echo $size > $R/fixtures/v1tm025.size
printf '%s  %s  %s bytes  read %s\n' $digest $F $size "$(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > $R/fixtures/v1tm025.digest
bash $D/prep1007.sh $SHA
NAME=comfy_pruned_v1tm025_${size}_resident_adaln
L=$R/dit_cache/minimax-h3/$NAME; todo=
if [ ! -e $L/$LEAFN/cache_dict.json ]; then
  # sulphur's converted weights of the file, if its cache has them by now: the folder its own stem names, complete
  # (531 files in its other Mystic folders) and at rest. Used by links, as planned before the update.
  M=$SC/$NAME/$LEAFN
  if [ -e $M/cache_dict.json ] && [ $M/cache_dict.json -nt $F ] && [ "$(ls $M | wc -l)" -ge 500 ] \
      && [ "$(find $M -maxdepth 1 -newermt '-180 seconds' | wc -l)" = 0 ] && [ ! -e $SH/$NAME/$LEAFN ]; then
    [ ! -L $L ] || rm $L
    rm -rf $L.new; mkdir -p $L.new/$LEAFN
    for f in $M/*; do [ "$(basename $f)" = cache_dict.json ] || ln -sf $f $L.new/$LEAFN/; done
    cp $M/cache_dict.json $L.new/$LEAFN/cache_dict.json
    mv $L.new $L; echo "$M" > $R/fixtures/v1tm025.leaf
  else
    # our own copy, converted once by the chain's first job (qconv); the jobs' cache folder is a link to it
    mkdir -p $SH/$NAME
    [ -L $L ] || { [ ! -e $L ] || { echo "prepq1007: $L exists and is no link"; exit 3; }; ln -s $SH/$NAME $L; }
    echo "$SH/$NAME/$LEAFN" > $R/fixtures/v1tm025.leaf
    [ -e $L/$LEAFN/cache_dict.json ] || todo=", still to convert (label qconv)"
  fi
fi
echo "prepq1007: ready: $F $size bytes, header hash $digest, converted weights $(cat $R/fixtures/v1tm025.leaf)$todo, tree $R/tree-${SHA:0:12}"
