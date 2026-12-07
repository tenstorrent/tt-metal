#!/bin/bash
# Task #1445: the data folder of the HyperFlow Flash quality clips, /home/smarton/fasth3/data/t1445.
#   prep1445.sh <commit of the author's branch>
# tree-<12 hex> = the branch's python files (git archive, nothing built), frames and cases.json from #1429 (checked),
# jit-a = a reflink copy of #1419's kernel cache of the main build 87a83b29395d (the build arm A runs on).
# Idempotent. No device, CPU only.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1445; S9=/home/smarton/fasth3/data/t1429; S19=/home/smarton/fasth3/data/t1419
SHA=$(git -C $G rev-parse "${1:?commit}^{commit}")
mkdir -p $R/tmp $R/out $R/frames $R/post
T=$R/tree-${SHA:0:12}
if [ "$(cat $T/COMMIT 2>/dev/null)" != "$SHA" ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; rm -rf $T; mv $T.new $T
fi
for f in ex4-first.png ex4-last.png; do [ -e $R/frames/$f ] || cp $S9/frames/$f $R/frames/$f; done
[ -e $R/cases.json ] || cp $S9/cases.json $R/cases.json
[ "$(sha256sum < $R/frames/ex4-first.png | cut -c1-64)" = fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9 ] || { echo "prep: ex4-first.png differs"; exit 3; }
[ "$(sha256sum < $R/frames/ex4-last.png | cut -c1-16)" = b7ceefb82f790081 ] || { echo "prep: ex4-last.png differs"; exit 3; }
if [ ! -e $R/jit-a.copied ]; then
  rm -rf $R/jit-a; cp -a --reflink=auto $S19/jit-main $R/jit-a; date > $R/jit-a.copied
fi
echo "prep ok: $T ($(find $T -type f | wc -l) files), frames $(ls $R/frames | wc -l), jit-a $(ls $R/jit-a | wc -l) entries"
