#!/bin/bash
# prep1253.sh: the data folder of task #1253 (CPU only, safe to rerun).
#   tree-68ead95632ea/    python tree of the head this task lands (the built libraries come from task 1140's worktree
#                         t1140-land; the head changes no C++)
#   dit_cache/minimax-h3  a copy of task #1236's folder: links to the v1t and v1tm025 leaves, text encoder, VAE decoder
#                         and encoder, audio, vision tower. No job builds a weight leaf.
#   jit                   kernel cache of our own, copied (reflink) from task #1230's, same build
#   frames/ex4-first-<W>x<H>.png  chat-int's ex4 first.jpg through serving's cover_crop to each size the web offers
#   cases.json            task #1236's (ex4 = the video half of chat-int's prompt)
set -eo pipefail
SHA=68ead95632ea991d7e87469b3d2626ac0a3eed53
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1253
R=/home/smarton/fasth3/data/t1253; Q=/home/smarton/fasth3/data/t1236; J=/home/smarton/fasth3/data/t1230/jit
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1253: $T.new is left from a stopped run: move it away first" >&2; exit 4; }; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1253 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1253: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }; cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
if [ -z "$(ls -A $R/jit)" ]; then cp -a --reflink=auto $J/. $R/jit/; echo "PREP1253 jit copied: $(find $R/jit -type f | wc -l) files"; fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, math, os
from PIL import Image
R = "/home/smarton/fasth3/data/t1253"
Q = "/home/smarton/fasth3/data/t1236"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"

def cover_crop(img, width, height):  # sulphur ltx_server/h3.py cover_crop, copied
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))

img = Image.open(f"{M}/ex4/first.jpg").convert("RGB"); img.load()
for width, height in ((1344, 768), (1536, 672), (768, 768), (768, 1344), (1024, 768), (768, 1024)):
    out = cover_crop(img, width, height)
    assert out.size == (width, height)
    path = f"{R}/frames/ex4-first-{width}x{height}"
    out.save(path + ".tmp.png"); os.replace(path + ".tmp.png", path + ".png")
    sha = hashlib.sha256(out.tobytes()).hexdigest()
    if (width, height) == (1344, 768):
        with Image.open(f"{Q}/frames/ex4-first.png") as im:  # the same pixels as the picture task 1236's clips started from
            assert hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() == sha, "not task 1236's picture"
    print("PREP1253 frame ex4 first", img.size, "->", out.size, sha[:16])
PY
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1253 broken link"; exit 3; }
echo "PREP1253 ok $T"
