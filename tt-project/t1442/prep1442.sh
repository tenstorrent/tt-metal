#!/bin/bash
# prep1442.sh: stage task #1442's data folder (CPU only, reflink copies; run through harness/bin/fasth3-cpu).
# The tree copy of the ltx-rt commit 74d30a3909cd (the tree of task #1422's S and 49-forward clips), task #1422's
# kernel cache, cases.json (ex4 and ex6 prompts) and ex4 / ex6 pictures (1344x768), each compared with task #1422's.
# Safe to run again: it skips what is there.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse 74d30a3909cd)
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1442; Q=$D/t1422; T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/jit $R/frames
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
diff -rq $Q/tree-${SHA:0:12} $T > $R/tmp/tree.diff 2>&1 || { echo "prep1442: the tree copy differs from task 1422's: $(head -c 400 $R/tmp/tree.diff)"; exit 3; }
[ -e $R/jit/.from-t1422 ] || { cp -a -n --reflink=auto $Q/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-t1422; }
for f in ex4-first.png ex4-last.png ex6-first.png ex6-last.png; do
  [ -e $R/frames/$f ] || cp -a --reflink=auto $Q/frames/$f $R/frames/$f
  cmp -s $Q/frames/$f $R/frames/$f || { echo "prep1442: $f differs from task 1422's"; exit 3; }
done
[ -e $R/cases.json ] || cp -a --reflink=auto $Q/cases.json $R/cases.json
cmp -s $Q/cases.json $R/cases.json || { echo "prep1442: cases.json differs from task 1422's"; exit 3; }
K=$(ls -d $R/jit/tt-metal-cache*/kernels | head -1)
echo "prep1442 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), frames $(ls $R/frames | wc -l)"
