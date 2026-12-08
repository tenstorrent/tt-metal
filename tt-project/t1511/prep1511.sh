#!/bin/bash
# prep1511.sh <commit>: what task 1511's dump job reads and writes under /home/smarton/fasth3/data/t1511. CPU only.
#   tree-<sha12>  the python side of the commit (models tests tt_py_test_utils_common conftest.py pytest.ini) from the
#                 git objects of the task's worktree, with a COMMIT file, made the way t1488/mktree1488.sh makes its
#                 trees. Task 1488 has a copy of the same commit, but the run script puts its driver inside the tree
#                 (pytest needs the tree's conftest files), so this task uses its own.
#   jit           this task's copy of the kernel cache of task 1488's jobs (data/t1488/jit, read only), so the job
#                 writes new kernels only here. A reflink copy where the volume allows it.
#   cases.json    the prompts, copied from data/t1488.
#   tmp out dump  empty folders.
# Everything that is already there is kept as it is.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1511; Q=/home/smarton/fasth3/data/t1511; S=/home/smarton/fasth3/data/t1488
SHA=$(git -C $G rev-parse --verify "${1:?commit}^{commit}")
T=$Q/tree-${SHA:0:12}
mkdir -p $Q/tmp $Q/out $Q/dump
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "prep1511: $T holds $(cat $T/COMMIT), not $SHA"; exit 3; }
if [ ! -e $Q/jit.copied ]; then
  [ -e $S/jit.copied ] || { echo "prep1511: no kernel cache at $S/jit"; exit 3; }
  rm -rf $Q/jit.new; cp -a --reflink=auto $S/jit $Q/jit.new; rm -rf $Q/jit; mv $Q/jit.new $Q/jit
  echo "from data/t1488/jit $(date -u +%FT%TZ)" > $Q/jit.copied
fi
[ -e $Q/cases.json ] || cp $S/cases.json $Q/cases.json
echo "prep1511 ok: $T ($(cat $T/COMMIT)); jit $(cat $Q/jit.copied); cases $(sha256sum < $Q/cases.json | cut -c1-12)"
