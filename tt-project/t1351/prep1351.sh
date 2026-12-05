#!/bin/bash
# prep1351.sh: the data folder of task #1351 (CPU only, safe to rerun). Nothing under another task's folder is changed.
#   tree-4601c870464c/    python tree of ltx-rt commit 4601c870464c (git archive of the project root's object store;
#                         the built libraries come from task 1140's worktree t1140-land: the commits since change no C++)
#   dit_cache/minimax-h3  a copy (reflink) of task #1328's folder: links to the v1t leaf, text encoder, VAE decoder and
#                         encoder, audio, vision tower. No job builds a leaf.
#   jit                   kernel cache of our own: HARD LINKS to the files of tasks #1328, #1329 and #1324 (stream,
#                         896x512 and 1120x640 shapes), same build. du counts a hard-linked file once.
#   frames/               ex4-first.png, ex4-last.png, ex4-ref.png: task #1328's; ex6-first.png, ex6-last.png: the
#                         mode-matrix case ex6 (camera motion) through serving's cover crop to 1344x768
#   casesf.json           task #1328's ex4 entry plus ex6 (the 'Generated video:' half of its prompt), same format
set -eo pipefail
SHA=4601c870464c95ebdfbc3f71aa295c67d4eb48ae
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1351; Q=/home/smarton/fasth3/data/t1328
M=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs   # read only
PY=$G/python_env/bin/python
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1351: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    mkdir $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1351 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1351: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
# the marker says the linking ended: a stopped run links again (no file is written over: -n)
if [ ! -e $R/jit.linked ]; then
    for q in $Q /home/smarton/fasth3/data/t1329 /home/smarton/fasth3/data/t1324; do
        cp -al -n $q/jit/. $R/jit/
    done
    find $R/jit -maxdepth 1 -name '.from-*' -delete
    date -u +%FT%TZ > $R/jit.linked; echo "PREP1351 jit linked: $(find $R/jit -type f | wc -l) files"
fi
for f in ex4-first.png ex4-last.png ex4-ref.png; do
    [ -e $R/frames/$f ] || { cp $Q/frames/$f $R/frames/$f.tmp && mv $R/frames/$f.tmp $R/frames/$f; }
    cmp -s $R/frames/$f $Q/frames/$f || { echo "PREP1351 $f is not task 1328's"; exit 3; }
done
"$PY" -I - "$M" "$R" "$Q" <<'PYEOF'
import hashlib, json, math, os, sys
from PIL import Image
M, R, Q = sys.argv[1:4]
def cover_crop(img, width, height):  # sulphur ltx_server/h3.py cover_crop, copied
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))
for src, dst in (("first.jpg", "ex6-first.png"), ("last.jpg", "ex6-last.png")):
    path = f"{R}/frames/{dst}"
    if not os.path.exists(path):
        out = cover_crop(Image.open(f"{M}/ex6/{src}").convert("RGB"), 1344, 768)
        out.save(path + ".tmp.png"); os.replace(path + ".tmp.png", path)
    assert Image.open(path).size == (1344, 768), path
cases = json.load(open(f"{Q}/casesf.json"))
text = open(f"{M}/ex6/prompt.txt").read()
video = text.split("Generated video:", 1)[1].strip()
out = {"ex4": cases["ex4"], "ex6": {"video_prompt": video, "chars": len(video), "sha256": hashlib.sha256(video.encode()).hexdigest()}}
path = f"{R}/casesf.json"
if os.path.exists(path):
    assert json.load(open(path)) == out, "casesf.json differs from what prep would write"
else:
    json.dump(out, open(path + ".tmp", "w"), indent=1); os.replace(path + ".tmp", path)
print("PREP1351 cases:", {k: (v["chars"], v["sha256"][:12]) for k, v in out.items()})
PYEOF
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1351 broken link"; exit 3; }
echo "PREP1351 ok $T; pictures sha256: $(cd $R/frames && sha256sum ex4-first.png ex4-last.png ex6-first.png ex6-last.png | cut -c1-16 | tr '\n' ' ')"
