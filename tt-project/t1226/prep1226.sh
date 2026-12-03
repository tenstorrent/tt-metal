#!/bin/bash
# prep1226.sh <ltx-rt commit>: the data folder of task #1226 (CPU only, safe to rerun). A copy of task #1205's
# prep1205.sh; what differs: every source is task #1205's own data folder, read only (its tree and cache folders cannot be
# shared: the run script copies the driver into the tree and the loader writes lock files beside the leaves), the second
# picture ex6 is added, and the two kept clips our chains start from are copied in.
#   tree-<sha12>/         python tree of the commit (the built libraries come from task 1140's worktree t1140-land)
#   dit_cache/minimax-h3  folders of our own holding the same links as task #1205's (the leaves its jobs load; read only):
#                         its LightX2V leaf and the others, text encoder, VAE, audio, vision tower. No job builds a leaf.
#   jit                   kernel cache of our own, copied (reflink) from task #1205's, same build
#   frames/ex4-first.png, ex4-last.png, ex6-first.png  chat-int's first.jpg and last.jpg through serving's cover_crop
#                         (sulphur ltx_server/h3.py: scale to cover, LANCZOS, centre crop) to 1344x768
#   cases.json            ex4, ex6 = the video half of chat-int's prompts
#   out/lxhc/             task #1205's kept clips lxhc-a-k1 and lxhc-mlev085-k8 (reflink copies): the clips ours start from
set -eo pipefail
SHA=$1
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project
R=/home/smarton/fasth3/data/t1226; Q=/home/smarton/fasth3/data/t1205
[ ${#SHA} = 40 ] || { echo "usage: prep1226.sh <40-char commit>"; exit 2; }
[ "$(cat $Q/tree-${SHA:0:12}/COMMIT)" = "$SHA" ] || { echo "PREP1226 task 1205's tree is not $SHA"; exit 3; }
mkdir -p $R/tmp $R/frames $R/out/lxhc $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
# the same python files as the tree task 1205's jobs ran (its job copies of the driver and the run-time build/profiler folder left out)
diff -rq -x '__pycache__' -x 'drive_t1205_*' -x '.pytest_cache' -x build $Q/tree-${SHA:0:12} $T || { echo "PREP1226 our tree differs from task 1205's"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    rm -rf $R/dit_cache.new; mkdir -p $R/dit_cache.new/minimax-h3
    for leaf in $Q/dit_cache/minimax-h3/*; do
        case $(basename $leaf) in comfy_pruned*) continue ;; esac
        cp -a $leaf $R/dit_cache.new/minimax-h3/
    done
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
if [ -z "$(ls -A $R/jit)" ]; then cp -a --reflink=auto $Q/jit/. $R/jit/; echo "PREP1226 jit copied: $(find $R/jit -type f | wc -l) files"; fi
for c in lxhc-a-k1 lxhc-mlev085-k8; do
    [ -e $R/out/lxhc/$c.json ] && continue
    for e in yuv aud.npy rows.npy enc.npy start.png pin.png json; do  # json last: a clip is kept once its json is there
        cp -a --reflink=auto $Q/out/lxhc/$c.$e $R/out/lxhc/$c.$e.tmp && mv $R/out/lxhc/$c.$e.tmp $R/out/lxhc/$c.$e
    done
    echo "PREP1226 clip $c copied from task 1205"
done
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, math, os
from PIL import Image
R = "/home/smarton/fasth3/data/t1226"
Q = "/home/smarton/fasth3/data/t1205"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"

def cover_crop(img, width, height):  # sulphur ltx_server/h3.py cover_crop, copied
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))

for case, name in (("ex4", "first"), ("ex4", "last"), ("ex6", "first")):
    img = Image.open(f"{M}/{case}/{name}.jpg").convert("RGB"); img.load()
    out = cover_crop(img, 1344, 768)
    assert out.size == (1344, 768)
    out.save(f"{R}/frames/{case}-{name}.tmp.png"); os.replace(f"{R}/frames/{case}-{name}.tmp.png", f"{R}/frames/{case}-{name}.png")
    sha = hashlib.sha256(out.tobytes()).hexdigest()
    if case == "ex4":  # the same pixels as the picture task 1205's chain started from
        with Image.open(f"{Q}/frames/{case}-{name}.png") as im:
            assert hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() == sha, f"{case}-{name}: not task 1205's picture"
    print("PREP1226 frame", case, name, img.size, sha[:16])
cases = {}
for case, want in (("ex4", (1215, "f5588a0c87f7")), ("ex6", None)):  # the text after 'Generated video:'
    text = open(f"{M}/{case}/prompt.txt").read()
    video = text[text.index("Generated video:") + len("Generated video:"):].strip()
    got = (len(video), hashlib.sha256(video.encode()).hexdigest()[:12])
    assert want is None or got == want, (case, got, want)
    cases[case] = {"video_prompt": video, "chars": got[0], "sha256": hashlib.sha256(video.encode()).hexdigest()}
assert cases["ex4"] == json.load(open(f"{Q}/cases.json"))["ex4"], "ex4's prompt is not task 1205's"
json.dump(cases, open(f"{R}/cases.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases.json.tmp", f"{R}/cases.json")
print("PREP1226 cases", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PY
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1226 broken link"; exit 3; }
echo "PREP1226 ok $T"
