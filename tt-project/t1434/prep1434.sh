#!/bin/bash
# prep1434.sh: stage task #1434's data folder (CPU only, reflink copies; run through harness/bin/fasth3-cpu).
# The tree copy of the task head 9ef37adb150f, task 1427's weights cache (the v1t leaf serving's load uses) with task
# 1424's old Eros leaf (q7a) beside it, both tasks' kernel caches (compiled on the same build), the old Eros file
# under the name its leaf was written for (q7a.safetensors, a link as in task 1424) and cases.json: the hedgehog ex4
# prompt of task 1427's cases.json, byte for byte, under both labels (hh, oe).
# Safe to run again: it skips what is there.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse 9ef37adb150f)
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1434; T=$R/tree-${SHA:0:12}
Q=comfy_pruned_q7a_40265608072_resident_adaln
mkdir -p $R/tmp $R/out $R/jit
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then
  rm -rf $R/dit_cache.new; cp -a --reflink=auto $D/t1427/dit_cache $R/dit_cache.new
  cp -a --reflink=auto $D/t1424/dit_cache/minimax-h3/$Q $R/dit_cache.new/minimax-h3/
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
[ -e $R/q7a.safetensors ] || ln -s /home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors $R/q7a.safetensors
if [ ! -e $R/jit/.from-t1427-t1424 ]; then
  cp -a -n --reflink=auto $D/t1427/jit/. $R/jit/ 2>/dev/null || true
  cp -a -n --reflink=auto $D/t1424/jit/. $R/jit/ 2>/dev/null || true
  touch $R/jit/.from-t1427-t1424
fi
if [ ! -e $R/cases.json ]; then
  python3 -I - $D/t1427/cases.json $R/cases.json.new <<'PY'
import json, sys
hh = json.load(open(sys.argv[1]))["hh"]
assert hh["video_prompt"].startswith("A bright, high-quality 3D animated commercial shot"), hh["video_prompt"][:60]
json.dump({"hh": hh, "oe": hh}, open(sys.argv[2], "w"), indent=1)
PY
  mv $R/cases.json.new $R/cases.json
fi
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
[ "$(stat -Lc %s $R/q7a.safetensors)" = 40265608072 ] || { echo "the old Eros file is not the size its leaf was written for"; exit 3; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "prep1434 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), leaves $(ls $R/dit_cache/minimax-h3 | wc -l), prompts $(python3 -I -c "import json,sys; print(sorted(json.load(open(sys.argv[1]))))" $R/cases.json)"
