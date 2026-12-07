#!/bin/bash
# prep1422.sh: stage task #1422's data folder (CPU only, reflink copies; run through harness/bin/fasth3-cpu).
# The tree copy of the ltx-rt tip 74d30a3909cd, task 1380's weights cache and kernel cache plus task 1143's
# cache leaf of the full-steps file v1n, the ex4 pictures as task 1315's driver fitted them (1344x768), the
# ex6 pictures of task 1351 (the face scene) and task 1351's casesf.json (ex4 and ex6 prompts; its ex4 prompt
# is byte-equal to task 1315's start-picture prompt). Safe to run again: it skips what is there.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse 74d30a3909cd)
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1422; Q=$D/t1380; T=$R/tree-${SHA:0:12}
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
N=comfy_pruned_v1n_40222982192_resident_adaln
if [ ! -d $R/dit_cache/minimax-h3/$N ]; then
  rm -rf $R/dit_cache/minimax-h3/$N.new
  cp -a --reflink=auto $D/t1143/dit_cache/minimax-h3/$N $R/dit_cache/minimax-h3/$N.new
  find $R/dit_cache/minimax-h3/$N.new -name '*.lock' -delete; mv $R/dit_cache/minimax-h3/$N.new $R/dit_cache/minimax-h3/$N
fi
[ -e $R/jit/.from-t1380 ] || { cp -a -n --reflink=auto $Q/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-t1380; }
for f in ex4-first.png ex4-last.png; do
  [ -e $R/frames/$f ] || cp -a --reflink=auto $D/t1315/frames/$f $R/frames/$f
  cmp -s $D/t1315/frames/$f $R/frames/$f || { echo "prep1422: $f differs from task 1315's"; exit 3; }
done
for f in ex6-first.png ex6-last.png; do
  [ -e $R/frames/$f ] || cp -a --reflink=auto $D/t1351/frames/$f $R/frames/$f
  cmp -s $D/t1351/frames/$f $R/frames/$f || { echo "prep1422: $f differs from task 1351's"; exit 3; }
done
[ -e $R/cases.json ] || cp -a --reflink=auto $D/t1351/casesf.json $R/cases.json
cmp -s $D/t1351/casesf.json $R/cases.json || { echo "prep1422: cases.json differs from task 1351's casesf.json"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "prep1422 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), ring_joint_sdpa variants $(ls $K/ring_joint_sdpa | wc -l), frames $(ls $R/frames | wc -l), leaves $(ls $R/dit_cache/minimax-h3 | wc -l)"
