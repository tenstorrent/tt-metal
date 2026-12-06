#!/bin/bash
# prep1400.sh: stage task #1400's data folder (CPU only, reflink copies; run through harness/bin/fasth3-cpu).
# The tree copy of the ltx-rt head 4357e651603e, task 1385's weights cache and kernel cache (the served ErosMax v1t
# leaf and the kernels of the 8 + 3 recipe at 1344x768), the start pictures of the two scenes at 1344x768 and
# cases.json with their prompts. Safe to run again: it skips what is there. Nothing of another task is changed.
#   scene 1  ex6   the mode-matrix case ex6 (woman and yak, the prompt asks for a slow camera orbit): task 1351's
#                  ex6-first.png and its prompt (the 'Generated video:' half), unchanged
#   scene 2  ex5w  the mode-matrix case ex5's start picture (Soundwave store) through the same cover crop, with a
#                  prompt of this task (prompt-ex5w.txt): the customer walks across the whole frame and leaves it
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse ${1:-4357e651603ed59f4ca6ff6b0b06889b5209ca1d})
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1400; Q=$D/t1385; T=$R/tree-${SHA:0:12}
M=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs   # read only
PY=$G/python_env/bin/python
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
[ -e $R/jit/.from-t1385 ] || { cp -a -n --reflink=auto $Q/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-t1385; }
[ -e $R/frames/ex6-first.png ] || cp -a --reflink=auto $D/t1351/frames/ex6-first.png $R/frames/ex6-first.png
cmp -s $D/t1351/frames/ex6-first.png $R/frames/ex6-first.png || { echo "prep1400: ex6-first.png differs from task 1351's"; exit 3; }
$PY - $M/ex5/first.jpg $R/frames/ex5w-first.png $D/t1351/casesf.json $G/tt-project/t1400/prompt-ex5w.txt $R/cases.json <<'PYEOF'
import hashlib, json, math, os, sys
from PIL import Image
src, dst, casesf, prompt, out = sys.argv[1:]
def cover_crop(img, w, h):  # serving's cover crop, as prep1351.sh
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))
if not os.path.exists(dst):
    cover_crop(Image.open(src).convert("RGB"), 1344, 768).save(dst + ".tmp.png"); os.replace(dst + ".tmp.png", dst)
assert Image.open(dst).size == (1344, 768)
ex6 = json.load(open(casesf))["ex6"]
p = " ".join(open(prompt).read().split())
cases = {"ex6": ex6, "ex5w": {"video_prompt": p, "chars": len(p), "sha256": hashlib.sha256(p.encode()).hexdigest()}}
for k, v in cases.items():
    assert hashlib.sha256(v["video_prompt"].encode()).hexdigest() == v["sha256"], k
new = json.dumps(cases, indent=1)
if os.path.exists(out):
    assert open(out).read() == new, "prep1400: cases.json differs from the prompts on disk"
else:
    open(out + ".tmp", "w").write(new); os.replace(out + ".tmp", out)
print("prep1400 cases:", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PYEOF
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "prep1400 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), frames $(ls $R/frames | wc -l), $(sha256sum $R/frames/*.png | cut -c1-12,65- | tr '\n' ' ')"
