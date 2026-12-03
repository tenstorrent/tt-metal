#!/bin/bash
# prep1243.sh: the data folder of task #1243 (CPU only, safe to rerun).
#   tree-51a4e808fa4c/    python tree of ltx-rt 51a4e808fa4c (the built libraries come from task 1140's worktree t1140-land)
#   dit_cache/minimax-h3  folders of our own holding the same links as task #1230's (read only): the v1t leaf, text
#                         encoder, VAE decoder and encoder, audio, vision tower. No Mystic leaf. No job builds a leaf.
#   jit                   kernel cache of our own: a reflink copy of task #1230's (our tree at value 0, job 430), then
#                         the files of task #1200's jit-ours it lacks (our tree at value 1, jobs 422 and 435); same build
#   frames/ex4-*.png      task #1230's pictures (chat-int's ex4 first.jpg and last.jpg through serving's cover_crop to
#                         1344x768, and first.jpg as it is); the start picture is checked against chat-int's file here
#   cases.json            ex4 = the video half of chat-int's prompt (task #1230's file)
set -eo pipefail
SHA=51a4e808fa4cca47283d69986316456cc35e3467
G=/home/smarton/fasth3/tt-metal
R=/home/smarton/fasth3/data/t1243; Q=/home/smarton/fasth3/data/t1230; J2=/home/smarton/fasth3/data/t1200/jit-ours
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    N=$(mktemp -d $R/tree.new.XXXXXX)
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $N
    echo $SHA > $N/COMMIT
    mv $N $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1243 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    N=$(mktemp -d $R/dit_cache.new.XXXXXX); mkdir -p $N/minimax-h3
    for leaf in $Q/dit_cache/minimax-h3/*; do
        case $(basename $leaf) in comfy_pruned_v1tm025_* | transformer_resident_adaln*) continue ;; esac
        cp -a $leaf $N/minimax-h3/
    done
    find $N -name '*.lock' -delete; mv $N $R/dit_cache
fi
if [ -z "$(ls -A $R/jit)" ]; then
    cp -a --reflink=auto $Q/jit/. $R/jit/; echo "PREP1243 jit copied from task 1230: $(find $R/jit -type f | wc -l) files"
    # task 1200's kernels of our tree at value 1: only while none of its our-tree jobs is running (no half-written file)
    if [ -z "$(grep -lsa 'runo120[0]' /proc/[0-9]*/cmdline 2>/dev/null | head -1)" ]; then
        cp -a --reflink=auto -n $J2/. $R/jit/; echo "PREP1243 jit with task 1200's jit-ours: $(find $R/jit -type f | wc -l) files"
    else
        echo "PREP1243 a runo1200 job runs: task 1200's kernels not merged"
    fi
fi
for f in ex4-first.png ex4-last.png ex4-ref.png; do
    [ -e $R/frames/$f ] || { cp $Q/frames/$f $R/frames/$f.tmp; mv $R/frames/$f.tmp $R/frames/$f; }
    cmp $Q/frames/$f $R/frames/$f
done
[ -e $R/cases.json ] || { cp $Q/cases.json $R/cases.json.tmp; mv $R/cases.json.tmp $R/cases.json; }
cmp $Q/cases.json $R/cases.json
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, math
from PIL import Image
R = "/home/smarton/fasth3/data/t1243"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"

def cover_crop(img, width, height):  # sulphur ltx_server/h3.py cover_crop, copied
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))

img = Image.open(f"{M}/ex4/first.jpg").convert("RGB"); img.load()
sha = hashlib.sha256(cover_crop(img, 1344, 768).tobytes()).hexdigest()
with Image.open(f"{R}/frames/ex4-first.png") as im:
    assert im.size == (1344, 768) and hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() == sha, "ex4-first.png is not chat-int's first.jpg cropped"
print("PREP1243 start picture ex4", img.size, sha[:16])
text = open(f"{M}/ex4/prompt.txt").read()
video = text[text.index("Generated video:") + len("Generated video:"):].strip()
case = json.load(open(f"{R}/cases.json"))["ex4"]
assert case["video_prompt"] == video and case["sha256"] == hashlib.sha256(video.encode()).hexdigest(), "ex4's prompt is not chat-int's"
print("PREP1243 case ex4", case["chars"], case["sha256"][:12])
PY
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1243 broken link"; exit 3; }
echo "PREP1243 ok $T"
