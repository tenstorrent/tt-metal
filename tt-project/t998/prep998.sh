#!/bin/bash
# t998 prep (from t990's prep990.sh), CPU only, safe to rerun: the data folder /home/smarton/fasth3/data/t998 with
#   tree-<sha12>/  a snapshot of <commit>'s Python (git archive; no checkout is moved)
#   dit_cache/     links to the converted weights t990's jobs used (read only)
#   jit/           our own kernel cache: a reflink copy of t990's (HyperFlow 6 s) plus what only t884's has (10 s)
#   prep998.sh <commit>
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t998; S=/home/smarton/fasth3/data/t990; B=$G/tt-project/worktrees/t889
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT; mv $T.new $T
fi
E=$R/dit_cache/minimax-h3
for e in $S/dit_cache/minimax-h3/*; do
  n=$(basename $e)
  case $n in comfy_pruned_*) continue ;; esac  # the 10Eros files: not loaded here
  [ -e $E/$n ] || [ -L $E/$n ] || ln -s $(readlink -f $e) $E/$n
done
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new; nice -n 19 cp -a --reflink=auto $S/jit $R/jit.new
  K=tt-metal-cache13535927564808533182  # the build both tasks ran: add the kernels only t884 compiled, keep ours
  nice -n 19 cp -a -n --reflink=auto /home/smarton/fasth3/data/t884/jit/$K/. $R/jit.new/$K/
  mv $R/jit.new $R/jit
fi
echo "prep998: tree $T, cache $(ls $E | tr '\n' ' '), jit $R/jit"
