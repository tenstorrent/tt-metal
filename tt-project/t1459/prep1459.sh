#!/bin/bash
# prep1459.sh: stage task #1459's data folder (CPU only; run through harness/bin/fasth3-cpu).
# Only the tree copy of the task branch's commit 1159a1ab1349 (models, tests and the pytest files, from git) and the
# folders the job writes (tmp, out). The weights cache, the kernel cache, cases.json and the start pictures are task
# 1431's, read in place under /home/smarton/fasth3/data/t1431 (ledger record 7789, renewed for this task).
# Safe to run again: it skips what is there.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1459; C=$D/t1431
SHA=$(git -C $G rev-parse 1159a1ab1349dba44994199beebe40c31ad60ac0^{commit})
T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
for f in $C/cases.json $C/frames/ex4-first.png $C/frames/ex2-first.png $C/dit_cache/minimax-h3 $C/jit/tt-metal-cache13535927564808533182/kernels; do
  [ -e $f ] || { echo "prep1459: task 1431's $f is missing"; exit 3; }
done
echo "prep1459 ok: tree $(cat $T/COMMIT), task 1431's kernel names $(ls $C/jit/tt-metal-cache13535927564808533182/kernels | wc -l), leaves $(ls $C/dit_cache/minimax-h3 | wc -l), frames $(ls $C/frames | wc -l)"
