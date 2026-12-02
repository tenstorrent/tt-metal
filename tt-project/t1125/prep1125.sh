#!/bin/bash
# prep1125.sh <ltx-rt commit>: the data folder of task #1125 (CPU only, safe to rerun).
#   tree-<sha12>/         python tree of the commit (the built libraries come from task 889's worktree)
#   dit_cache/minimax-h3  a copy of task #1109's cache folder: folders of our own holding links to the converted
#                         leaves (read only), so a lock file lands here, never in another task's or sulphur's folder
#   jit                   kernel cache, a reflink copy of task #1100's (same build, task 889)
#   frames/ex4-first.png  serving's start frame of case ex4, cover-cropped to 1344x768 (task #1109's file)
#   cases.json            ex1, ex4 = the text after 'Generated video:' of chat-int's prompts (c4 = task #1060's case 4, unused)
set -eo pipefail
SHA=$1
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project
R=/home/smarton/fasth3/data/t1125; Q=/home/smarton/fasth3/data/t1109
[ ${#SHA} = 40 ] || { echo "usage: prep1125.sh <40-char commit>"; exit 2; }
mkdir -p $R/tmp $R/frames $R/out
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
[ -d $R/dit_cache ] || { rm -rf $R/dit_cache.new; cp -a $Q/dit_cache $R/dit_cache.new; find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache; }
[ -d $R/jit ] || { rm -rf $R/jit.new; nice -n 19 cp -a --reflink=auto /home/smarton/fasth3/data/t1100/jit $R/jit.new; mv $R/jit.new $R/jit; }
[ -e $R/frames/ex4-first.png ] || { cp $Q/frames/ex4-first.png $R/frames/ex4-first.png.tmp; mv $R/frames/ex4-first.png.tmp $R/frames/ex4-first.png; }
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, os
R = "/home/smarton/fasth3/data/t1125"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"
c4 = json.load(open("/home/smarton/fasth3/tt-metal/tt-project/t1060/cases.json"))["4"]["video_prompt"]
cases = {"c4": {"video_prompt": c4, "chars": len(c4), "sha256": hashlib.sha256(c4.encode()).hexdigest()}}
for case, want in (("ex4", (1215, "f5588a0c87f7")), ("ex1", (1336, "7a25fef858ea"))):  # the text after 'Generated video:'
    text = open(f"{M}/{case}/prompt.txt").read()
    video = text[text.index("Generated video:") + len("Generated video:"):].strip()
    got = (len(video), hashlib.sha256(video.encode()).hexdigest()[:12])
    assert got == want, (case, got, want)
    cases[case] = {"video_prompt": video, "chars": got[0], "sha256": hashlib.sha256(video.encode()).hexdigest()}
assert cases["c4"]["sha256"].startswith("56e2aa09410d"), cases["c4"]["sha256"]
json.dump(cases, open(f"{R}/cases.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases.json.tmp", f"{R}/cases.json")
print("PREP1125 cases", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PY
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1125 broken link"; exit 3; }
echo "PREP1125 ok $T"
