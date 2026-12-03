#!/bin/bash
# prep1216.sh <ltx-rt commit>: the data folder of task #1216 (CPU only, safe to rerun).
#   tree-<sha12>/         python tree of the commit (the built libraries come from task 1140's worktree t1140-land)
#   dit_cache/minimax-h3  folders of our own copied from task #1203's (links to task #1136's converted leaves, read
#                         only): base H3, its HyperFlow leaf, text encoder, VAE, audio, vision tower. No ErosMax and
#                         no LightX2V leaf.
#   jit                   kernel cache of our own, seeded here from task #1203's cache of the same build (a reflink copy)
#   frames/ex4-first.png, ex4-last.png  chat-int's ex4 first.jpg and last.jpg through serving's cover_crop
#                         (sulphur ltx_server/h3.py: scale to cover, LANCZOS, centre crop) to 1344x768
#   cases.json            ex4 = the video half of chat-int's ex4 prompt
set -eo pipefail
SHA=$1
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project
R=/home/smarton/fasth3/data/t1216; Q=/home/smarton/fasth3/data/t1203
[ ${#SHA} = 40 ] || { echo "usage: prep1216.sh <40-char commit>"; exit 2; }
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then
    rm -rf $R/dit_cache.new; mkdir -p $R/dit_cache.new/minimax-h3
    for leaf in $Q/dit_cache/minimax-h3/*; do
        case $(basename $leaf) in comfy_pruned*|*fl2v_turbo*) continue ;; esac
        cp -a $leaf $R/dit_cache.new/minimax-h3/
    done
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
if [ -z "$(find $R/jit -type f -print -quit)" ]; then
    cp -a --reflink=auto $Q/jit/. $R/jit/ && echo "PREP1216 kernels seeded from $Q/jit: $(find $R/jit -type f | wc -l) files"
fi
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, math, os
from PIL import Image
R = "/home/smarton/fasth3/data/t1216"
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
    print("PREP1216 frame", name, img.size, hashlib.sha256(out.tobytes()).hexdigest()[:16])
cases = {}
for case, want in (("ex4", (1215, "f5588a0c87f7")),):  # the text after 'Generated video:'
    text = open(f"{M}/{case}/prompt.txt").read()
    video = text[text.index("Generated video:") + len("Generated video:"):].strip()
    got = (len(video), hashlib.sha256(video.encode()).hexdigest()[:12])
    assert got == want, (case, got, want)
    cases[case] = {"video_prompt": video, "chars": got[0], "sha256": hashlib.sha256(video.encode()).hexdigest()}
json.dump(cases, open(f"{R}/cases.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases.json.tmp", f"{R}/cases.json")
print("PREP1216 cases", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PY
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1216 broken link"; exit 3; }
echo "PREP1216 ok $T"
