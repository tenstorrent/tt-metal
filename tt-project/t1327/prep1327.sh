#!/bin/bash
# prep1327.sh: stage task #1327's inputs under /home/smarton/fasth3/data/t1327 (CPU only, no device):
#   tree-a7d5d4bbed62  the Python tree of ltx-rt's head a7d5d4bbed62 (git archive; it runs on task 1140's build:
#                      1f60777b73a1..a7d5d4bbed62 changes one test file)
#   dit_cache          a reflink copy of task 1316's weights cache (locks removed); the old Eros leaf is built into it
#   jit                the kernel cache: task 1316's, then no-clobber merges of tasks 1253's and 1318's (their kernels
#                      for portrait, square, 5 s and 15 s)
#   frames             ex4 first and last pictures per canvas: 1344x768 from task 1316, portrait and square firsts
#                      from task 1253, their lasts by serving's cover crop of the same source jpg (opened read-only)
#   casesf.json        the prompts of task 1236 (task 1316's copy)
# Nothing of another task is changed. A rerun keeps what is there.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse a7d5d4bbed62)
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1327; Q=$D/t1316; T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/jit $R/frames
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then
  rm -rf $R/dit_cache.new; cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
for t in t1316 t1253 t1318; do
  [ -d $D/$t/jit ] || continue
  [ -e $R/jit/.from-$t ] || { cp -a -n --reflink=auto $D/$t/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-$t; }
done
F=$R/frames
[ -e $F/ex4-first-1344x768.png ] || cp -a --reflink=auto $Q/frames/ex4-first.png $F/ex4-first-1344x768.png
[ -e $F/ex4-last-1344x768.png ] || cp -a --reflink=auto $Q/frames/ex4-last.png $F/ex4-last-1344x768.png
for s in 768x1344 768x768; do
  [ -e $F/ex4-first-$s.png ] || cp -a --reflink=auto $D/t1253/frames/ex4-first-$s.png $F/ex4-first-$s.png
done
[ -e $R/casesf.json ] || cp -a --reflink=auto $Q/casesf.json $R/casesf.json
# the lasts of portrait and square: serving's cover crop (a copy of task 1236's) of the source jpg; the same crop of
# first.jpg must give task 1253's first pictures, or the crop is not the one those clips were made with
$G/python_env/bin/python - $F <<'EOF'
import math, sys
import numpy as np
from PIL import Image
M, F = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4", sys.argv[1]
def cover_crop(img, width, height):
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))
for w, h in ((1344, 768), (768, 1344), (768, 768)):
    first = np.asarray(cover_crop(Image.open(f"{M}/first.jpg").convert("RGB"), w, h))
    have = np.asarray(Image.open(f"{F}/ex4-first-{w}x{h}.png").convert("RGB"))
    assert have.shape == first.shape and np.array_equal(have, first), f"ex4-first-{w}x{h}.png is not the cover crop of first.jpg"
    last, dst = cover_crop(Image.open(f"{M}/last.jpg").convert("RGB"), w, h), f"{F}/ex4-last-{w}x{h}.png"
    try:
        old = np.asarray(Image.open(dst).convert("RGB"))
        assert np.array_equal(old, np.asarray(last)), f"{dst} is not the cover crop of last.jpg"
    except FileNotFoundError:
        last.save(dst + ".tmp.png"); __import__("os").replace(dst + ".tmp.png", dst)
print("frames ok")
EOF
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "prep1327 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), frames $(ls $F | wc -l)"
