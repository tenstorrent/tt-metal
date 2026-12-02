#!/bin/bash
# prep1166.sh: the data folder of task #1166's device jobs (CPU only; safe to rerun).
#   tree-<sha12>/  python tree of the ltx-rt head named in COMMIT.run (the built libraries: worktrees/t1140-land)
#   jit/           kernel cache: reflink copies of #1125's (tip build, its 448x256 twins) and #1143's (v1n, the four off)
#   dit_cache/     a folder of our own with #1143's links to the converted weights (v1n, base H3, the VAEs, the text
#                  encoder): a leaf the tree converts lands here, never in another owner's cache
#   cases.json     case ex4 of #1143 (the prompt of the reference run, checked by its sha256)
#   frames/        the 448x256 start frame of ex4 the reference run read (checked by its sha256)
#   ref -> the ComfyUI reference's folder: ref/ex4-s44-f22/{noise-video,noise-audio,sigmas}.npy
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1166; D=$P/t1166
Q=/home/smarton/fasth3/data
SHA=$(head -1 $D/COMMIT.run); T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/frames
if [ ! -e $T ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -e $R/jit ]; then
  rm -rf $R/jit.new
  nice -n 19 cp -a --reflink=auto $Q/t1125/jit $R/jit.new
  nice -n 19 cp -an --reflink=auto $Q/t1143/jit-tip/. $R/jit.new/
  mv $R/jit.new $R/jit
fi
if [ ! -e $R/dit_cache ]; then
  rm -rf $R/dit_cache.new
  cp -a --reflink=auto $Q/t1143/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete
  rm -f $R/dit_cache.new/minimax-h3/comfy_pruned_v1nm025_40222982264_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16  # a link; Mystic is not this task's
  rmdir $R/dit_cache.new/minimax-h3/comfy_pruned_v1nm025_40222982264_resident_adaln
  mv $R/dit_cache.new $R/dit_cache
fi
cp -n $Q/t1125/frames/ex4-first-448x256.png $R/frames/ex4-first-448x256.png
python3 - $Q/t1143/cases.json $R $Q/t1124/ex4-prompt.txt <<'PY'
import hashlib, json, sys
case = json.load(open(sys.argv[1]))["ex4"]
text = open(sys.argv[3]).read()
assert case["video_prompt"] == text, "the case's prompt is not the reference run's prompt file"
assert hashlib.sha256(text.encode()).hexdigest() == case["sha256"] and case["sha256"].startswith("f5588a0c87f713f7"), case["sha256"]
frame = hashlib.sha256(open(f"{sys.argv[2]}/frames/ex4-first-448x256.png", "rb").read()).hexdigest()
assert frame.startswith("8a26c86dae2c0f10"), frame  # what the reference run logged for its start frame
json.dump({"ex4": case}, open(f"{sys.argv[2]}/cases.json", "w"), indent=1)
PY
echo "prep1166 ok: $T, $(ls $R/jit | tr '\n' ' '), $(ls $R/dit_cache/minimax-h3 | tr '\n' ' ')"
