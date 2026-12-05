#!/bin/bash
# prep1318.sh: the data folder of task #1318 (two passes for portrait and square on three seeds; the user's order,
# message id 3131). CPU only, safe to run again. After task #1302's prep1302.sh:
#   tree       a copy of ltx-rt landing f08d45a1ebf1 (models, tests), from the project root's git objects (read only)
#   dit_cache  task 1302's folder of links to the weight caches (the same tree ran on it), copied; locks left out
#   jit        task 1302's kernel cache, copied as reflinks (btrfs): the shapes of task 1253 plus this tree's kernels
#   cases, start pictures of 768x1344 and 768x768: task 1253's files, the ones the one-seed rows were made from
set -eo pipefail
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
G=/home/smarton/fasth3/tt-metal
R=/home/smarton/fasth3/data/t1318; Q=/home/smarton/fasth3/data/t1253; Q2=/home/smarton/fasth3/data/t1302
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
  [ ! -e $T.new ] || { echo "PREP1318 $T.new is left from a stopped run: move it away first" >&2; exit 4; }
  mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT
  mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1318 the tree is not $SHA" >&2; exit 3; }
if [ ! -d $R/dit_cache ]; then
  [ ! -e $R/dit_cache.new ] || { echo "PREP1318 $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }
  cp -a --reflink=auto $Q2/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete
  mv $R/dit_cache.new $R/dit_cache
fi
if [ -z "$(ls -A $R/jit)" ]; then
  cp -a --reflink=auto $Q2/jit/. $R/jit/
  echo "PREP1318 jit copied: $(find $R/jit -type f | wc -l) files"
fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
cmp -s $R/cases.json $Q/cases.json || { echo "PREP1318 cases.json differs from task 1253's" >&2; exit 3; }
for s in 768x1344 768x768; do
  F=frames/ex4-first-$s.png
  [ -e $R/$F ] || { cp $Q/$F $R/$F.tmp && mv $R/$F.tmp $R/$F; }
  cmp -s $R/$F $Q/$F || { echo "PREP1318 $F differs from task 1253's" >&2; exit 3; }
  echo "PREP1318 start picture $s sha256 $(sha256sum < $R/$F | cut -c1-16)"
done
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1318 broken link under $R/dit_cache" >&2; exit 3; }
echo "PREP1318 ok $T"
