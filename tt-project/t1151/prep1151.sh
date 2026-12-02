#!/bin/bash
# prep1151.sh <ltx-rt commit>: the data folder of task #1151 (CPU only, safe to rerun).
#   tree-<sha12>/         python tree of the commit (the built libraries come from task 1140's worktree t1140-land:
#                         the build of the ltx-rt tip after the weekly main merge 0a817e50a13a)
#   dit_cache/minimax-h3  a copy of task #1136's cache folder: folders of our own holding links to the converted
#                         leaves (read only), so a lock file lands here, never in another task's or sulphur's folder;
#                         the float32 VAE encoder's leaf (blx04 job 153 wrote it) is copied, not linked
#   jit                   kernel cache of our own, empty at first: the kernels of the pre-merge build do not fit
#   frames/ex4-first.png  serving's start frame of case ex4, cover-cropped to 1344x768 (task #1109's file)
#   frames/ex4-last.jpg   chat-int's ex4 end frame as it is (the pipeline cover-crops a second keyframe itself)
#   cases.json            ex4 = the video half of chat-int's ex4 prompt
set -eo pipefail
SHA=$1
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project
R=/home/smarton/fasth3/data/t1151; Q=/home/smarton/fasth3/data/t1136; F=/home/smarton/fasth3/data/t1122/frames
[ ${#SHA} = 40 ] || { echo "usage: prep1151.sh <40-char commit>"; exit 2; }
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
[ -d $R/dit_cache ] || { rm -rf $R/dit_cache.new; cp -a $Q/dit_cache $R/dit_cache.new; find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache; }
[ -e $R/frames/ex4-first.png ] || { cp $F/ex4-first.png $R/frames/ex4-first.png.tmp; mv $R/frames/ex4-first.png.tmp $R/frames/ex4-first.png; }
[ -e $R/frames/ex4-last.jpg ] || { cp /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/last.jpg $R/frames/ex4-last.jpg.tmp; mv $R/frames/ex4-last.jpg.tmp $R/frames/ex4-last.jpg; }
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, os
R = "/home/smarton/fasth3/data/t1151"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"
cases = {}
for case, want in (("ex4", (1215, "f5588a0c87f7")),):  # the text after 'Generated video:'
    text = open(f"{M}/{case}/prompt.txt").read()
    video = text[text.index("Generated video:") + len("Generated video:"):].strip()
    got = (len(video), hashlib.sha256(video.encode()).hexdigest()[:12])
    assert got == want, (case, got, want)
    cases[case] = {"video_prompt": video, "chars": got[0], "sha256": hashlib.sha256(video.encode()).hexdigest()}
json.dump(cases, open(f"{R}/cases.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases.json.tmp", f"{R}/cases.json")
print("PREP1151 cases", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PY
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1151 broken link"; exit 3; }
echo "PREP1151 ok $T"
