#!/bin/bash
# prep1236.sh: the data folder of task #1236 (CPU only, safe to rerun).
#   tree-51a4e808fa4c/    python tree of ltx-rt 51a4e808fa4c (the built libraries come from task 1140's worktree t1140-land)
#   dit_cache/minimax-h3  folders of our own holding the same links as task #1230's (read only): the v1t and v1tm025
#                         leaves, text encoder, VAE decoder and encoder, audio, vision tower. No job builds a leaf.
#   jit                   kernel cache of our own, copied (reflink) from task #1230's, same build (copy it only while
#                         no task 1230 job runs, so no half-written kernel comes along)
#   frames/ex4-first.png, ex4-last.png  chat-int's first.jpg and last.jpg through serving's cover_crop to 1344x768
#   frames/ex4-ref.png    chat-int's ex4 first.jpg as it is (RGB): the one plain reference picture
#   cases.json            ex4 = the video half of chat-int's prompt
set -eo pipefail
SHA=51a4e808fa4cca47283d69986316456cc35e3467
G=/home/smarton/fasth3/tt-metal
R=/home/smarton/fasth3/data/t1236; Q=/home/smarton/fasth3/data/t1230; J=/home/smarton/fasth3/data/t1230/jit
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1236 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    rm -rf $R/dit_cache.new; mkdir -p $R/dit_cache.new/minimax-h3
    for leaf in $Q/dit_cache/minimax-h3/*; do
        case $(basename $leaf) in transformer_resident_adaln*) continue ;; esac
        cp -a $leaf $R/dit_cache.new/minimax-h3/
    done
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
if [ -z "$(ls -A $R/jit)" ]; then cp -a --reflink=auto $J/. $R/jit/; echo "PREP1236 jit copied: $(find $R/jit -type f | wc -l) files"; fi
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, math, os
from PIL import Image
R = "/home/smarton/fasth3/data/t1236"
Q = "/home/smarton/fasth3/data/t1230"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"

def cover_crop(img, width, height):  # sulphur ltx_server/h3.py cover_crop, copied
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))

for name in ("first", "last"):
    img = Image.open(f"{M}/ex4/{name}.jpg").convert("RGB"); img.load()
    out = cover_crop(img, 1344, 768)
    assert out.size == (1344, 768)
    out.save(f"{R}/frames/ex4-{name}.tmp.png"); os.replace(f"{R}/frames/ex4-{name}.tmp.png", f"{R}/frames/ex4-{name}.png")
    sha = hashlib.sha256(out.tobytes()).hexdigest()
    with Image.open(f"{Q}/frames/ex4-{name}.png") as im:  # the same pixels as the picture task 1230's clips started from
        assert hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() == sha, f"ex4-{name}: not task 1230's picture"
    print("PREP1236 frame ex4", name, img.size, sha[:16])
ref = Image.open(f"{M}/ex4/first.jpg").convert("RGB"); ref.load()
assert 0.25 <= ref.width / ref.height <= 4, ref.size  # serving's limit for a reference picture
ref.save(f"{R}/frames/ex4-ref.tmp.png"); os.replace(f"{R}/frames/ex4-ref.tmp.png", f"{R}/frames/ex4-ref.png")
print("PREP1236 reference picture", ref.size, hashlib.sha256(ref.tobytes()).hexdigest()[:16])
text = open(f"{M}/ex4/prompt.txt").read()
video = text[text.index("Generated video:") + len("Generated video:"):].strip()
got = (len(video), hashlib.sha256(video.encode()).hexdigest()[:12])
assert got == (1215, "f5588a0c87f7"), got
cases = {"ex4": {"video_prompt": video, "chars": got[0], "sha256": hashlib.sha256(video.encode()).hexdigest()}}
assert cases["ex4"] == json.load(open(f"{Q}/cases.json"))["ex4"], "ex4's prompt is not task 1230's"
json.dump(cases, open(f"{R}/cases.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases.json.tmp", f"{R}/cases.json")
print("PREP1236 cases", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PY
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1236 broken link"; exit 3; }
echo "PREP1236 ok $T"
