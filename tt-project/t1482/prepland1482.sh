#!/bin/bash
# prepland1482.sh: stages the landing job's inputs under /home/smarton/fasth3/data/t1482: the tree of the commit in
# LAND.sha (git archive, as task 1449's prep does it) and reflink copies of task 1449's dit_cache and jit.
# CPU only; run it through harness/bin/fasth3-cpu.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/t1449; R=/home/smarton/fasth3/data/t1482
SHA=$(head -c 40 "$D/LAND.sha"); T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
for d in dit_cache jit; do
  if [ ! -e $R/$d ]; then rm -rf $R/$d.part; cp -a --reflink=auto $S/$d $R/$d.part; mv $R/$d.part $R/$d; fi
done
find $R/dit_cache -name '*.lock' -delete
[ -z "$(find $R/dit_cache $R/jit -xtype l -print -quit)" ] || { echo "PREPLAND1482 broken link under dit_cache or jit"; exit 3; }
for f in cases.json frames/ex4-first.png frames/ex4-last.png frames/ex2-first.png frames/ex2-last.png; do
  [ -s $R/$f ] || { echo "PREPLAND1482 missing $R/$f"; exit 3; }
done
cmp -s $R/cases.json $S/cases.json || { echo "PREPLAND1482 cases.json differs from task 1449's"; exit 3; }
echo "PREPLAND1482 ok: tree $(cat $T/COMMIT); $(ls $R | tr '\n' ' ')"
