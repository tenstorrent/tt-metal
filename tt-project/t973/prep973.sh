#!/bin/bash
# t973: the data folder of its blx04 jobs, t962's (from prep962.sh). A tree snapshot of one commit of the task's worktree
# (prep973.sh <commit>, kept as tree-<sha12>), hard links of #959's kernel cache (same binaries path, worktrees/t889)
# and links to the converted weights #955's jobs ran on. Nothing is converted or built. A rerun changes nothing.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=$P/worktrees/t973; R=/home/smarton/fasth3/data/t962
S=/home/smarton/fasth3/data/t955; J=/home/smarton/fasth3/data/t959/jit; B=$P/worktrees/t889
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT
  mv $T.new $T
fi
[ -d $R/jit ] || { rm -rf $R/jit.new; cp -al $J $R/jit.new; mv $R/jit.new $R/jit; }
E=$R/dit_cache/minimax-h3
for e in $S/dit_cache/minimax-h3/*; do
  [ -e $E/$(basename $e) ] || ln -s "$(readlink -f $e)" $E/$(basename $e)
done
echo "prep ok: $T at $(cat $T/COMMIT); kernels $R/jit ($(ls $R/jit | wc -l) entries); weights $(ls $E | wc -l) entries"
