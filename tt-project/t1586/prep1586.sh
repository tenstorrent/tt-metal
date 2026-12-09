#!/bin/bash
# prep1586.sh: task 1586's data folder. CPU only; run through fasth3-cpu.
# The trees of both commits (models, tests) as archive copies, cases.json, and one kernel cache per build as this task's
# own copy (so this task's jobs write new kernels only under data/t1586): jit-a for tree 48f9f6a47a13 (build worktree
# t1442-build, cache of task 1581) and jit-b for the ltx-rt tip 632e733c6260 (build f1d42f712847, cache of task 1526).
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; Q=/home/smarton/fasth3/data/t1586
mkdir -p $Q/tmp $Q/out
for SHA in 48f9f6a47a132eb8f95c11758282dfad0ab946db 632e733c626087492d717b6d6af0542bfe0d98a1; do
  T=$Q/tree-${SHA:0:12}
  if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT; mv $T.new $T
  fi
  echo "tree $T: $(cat $T/COMMIT)"
done
[ -e $Q/cases.json ] || cp /home/smarton/fasth3/data/t1581/cases.json $Q/cases.json
for pair in a:t1581 b:t1526; do
  k=${pair%%:*}; src=/home/smarton/fasth3/data/${pair#*:}/jit
  if [ ! -e $Q/jit-$k.copied ]; then
    rm -rf $Q/jit-$k.new; cp -a $src $Q/jit-$k.new; mv $Q/jit-$k.new $Q/jit-$k
    echo "from $src $(TZ=America/Toronto date '+%F %T EST')" > $Q/jit-$k.copied
  fi
  echo "jit-$k: $(cat $Q/jit-$k.copied)"
done
echo PREP1586_DONE
