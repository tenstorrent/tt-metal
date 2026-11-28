#!/bin/bash
# t977: the data folder of its blx04 job (from t960's prep960.sh). A tree snapshot of one commit (prep977.sh <commit>,
# kept as tree-<sha12>), links to the converted weights #828's folder names (one link per variant that still resolves,
# in component folders of our own), #828's key frames, and our own kernel cache: reflink copies of #946's (10 s text,
# with the no-pooled op) and #960's (image and 6 s shapes). Nothing is converted or built. A rerun changes nothing.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t977; S=/home/smarton/fasth3/data/t828; B=$G/tt-project/worktrees/t946
HEAD_SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=$R/tree-${HEAD_SHA:0:12}
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree"; exit 3; }
mkdir -p $R/tmp $R/out $R/dit_cache/minimax-h3
if [ "$(cat $T/COMMIT 2>/dev/null)" != $HEAD_SHA ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $HEAD_SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $HEAD_SHA > $T.new/COMMIT
  mv $T.new $T
fi
E=$R/dit_cache/minimax-h3
for c in $S/dit_cache/minimax-h3/*; do
  n=$(basename $c)
  for v in $c/*; do
    [ -e "$v" ] || continue  # a variant whose target is gone
    mkdir -p $E/$n
    [ -e $E/$n/$(basename $v) ] || ln -s "$(readlink -f "$v")" $E/$n/$(basename $v)
  done
done
[ -e $R/keys ] || ln -s $S/keys $R/keys
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new
  nice -n 19 cp -a --reflink=auto /home/smarton/fasth3/data/t946/jit $R/jit.new
  nice -n 19 cp -an --reflink=auto /home/smarton/fasth3/data/t960/jit/. $R/jit.new/
  mv $R/jit.new $R/jit
fi
echo "prep ok: $T at $(cat $T/COMMIT); weights $(ls $E | tr '\n' ' '); kernel cache $R/jit"
