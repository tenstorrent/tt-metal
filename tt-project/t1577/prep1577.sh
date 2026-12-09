#!/bin/bash
# prep1577.sh <commit>: task 1577's device-side data folder. CPU only, light (an archive of the python side, a reflink copy).
# The tree of <commit> (models, tests) as an archive copy, and task 1526's kernel cache as this task's own copy (the cache
# that blx04 job 338 used with the shared build f1d42f712847 on ltx-rt head 632e733c6260), so this task's jobs write new
# kernels only under data/t1577.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; Q=/home/smarton/fasth3/data/t1577; R=/home/smarton/fasth3/data/t1526
SHA=$(git -C $G rev-parse --verify "${1:?commit}^{commit}")
T=$Q/tree-${SHA:0:12}
mkdir -p $Q/tmp $Q/dev
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
echo "tree $T: $(cat $T/COMMIT)"
if [ ! -e $Q/jit.copied ]; then
  rm -rf $Q/jit.new; cp -a --reflink=auto $R/jit $Q/jit.new; mv $Q/jit.new $Q/jit
  echo "from data/t1526/jit $(TZ=America/Toronto date '+%F %T EST')" > $Q/jit.copied
fi
echo "jit: $(cat $Q/jit.copied)"; echo PREP1577_DONE
