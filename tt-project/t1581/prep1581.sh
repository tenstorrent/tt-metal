#!/bin/bash
# prep1581.sh <commit>: task 1581's data folder. CPU only; run through fasth3-cpu.
# The tree of <commit> (models, tests) as an archive copy, task 1510's kernel cache as this task's own copy
# (so this task's job writes new kernels only under data/t1581), and task 1510's cases.json.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; Q=/home/smarton/fasth3/data/t1581; R=/home/smarton/fasth3/data/t1510
SHA=$(git -C $G rev-parse --verify "${1:?commit}^{commit}")
T=$Q/tree-${SHA:0:12}
mkdir -p $Q/tmp $Q/out
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
echo "tree $T: $(cat $T/COMMIT)"
[ -e $Q/cases.json ] || cp $R/cases.json $Q/cases.json
# the dense clips (task 1510's job 135, byte-identical to job 147's) under this task's out folder, read only
[ -e $Q/out/flashq256_10 ] || ln -s $R/out/flashq256_10 $Q/out/flashq256_10
if [ ! -e $Q/jit.copied ]; then
  rm -rf $Q/jit.new; cp -a $R/jit $Q/jit.new; mv $Q/jit.new $Q/jit
  echo "from data/t1510/jit $(TZ=America/Toronto date '+%F %T EST')" > $Q/jit.copied
fi
echo "jit: $(cat $Q/jit.copied)"; echo PREP1581_DONE
