#!/bin/bash
# prep1405.sh: stage task #1405's data folder (CPU only, reflink copies; run through harness/bin/fasth3-cpu).
# The tree copy of the head named (part A's head), task 1385's weights cache (both served files' leaves), the kernel
# caches of tasks 1342, 1380 and 1386 merged (one build), the pictures as task 1385 staged them (task 1315's fit of
# ex4 at 1344x768 and the two 768x1344 ones its run script checks) and task 1315's cases.json (the prompt).
# Safe to run again: it skips what is there.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse ${1:?the head to stage})
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1405; Q=$D/t1385; T=$R/tree-${SHA:0:12}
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
for q in t1342 t1380 t1386; do  # task 1385's own kernel cache is gone; these three hold the same build's kernels
  [ -e $R/jit/.from-$q ] || { cp -a -n --reflink=auto $D/$q/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-$q; }
done
for f in ex4-first.png ex4-last.png ex4-first-768x1344.png ex1-first-768x1344.png; do
  [ -e $R/frames/$f ] || cp -a --reflink=auto $Q/frames/$f $R/frames/$f
  cmp -s $Q/frames/$f $R/frames/$f || { echo "prep1405: $f differs from task 1385's"; exit 3; }
done
[ -e $R/cases.json ] || cp -a --reflink=auto $D/t1315/cases.json $R/cases.json
cmp -s $D/t1315/cases.json $R/cases.json || { echo "prep1405: cases.json differs from task 1315's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "prep1405 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), ring_joint_sdpa variants $(ls $K/ring_joint_sdpa | wc -l), frames $(ls $R/frames | wc -l)"
