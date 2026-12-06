#!/bin/bash
# prep1385.sh: stage task #1385's data folder (CPU only, reflink copies; run through harness/bin/fasth3-cpu).
# The tree copy of the landing head 3170ed33b257 (ltx-rt 17a93d75a765 plus the key's commit), task 1342's weights cache and kernel cache (its jit holds the
# kernels of the served matmul switches and of all of them at full fidelity), the ex4 pictures as task 1315's
# driver fitted them (1344x768) and its cases.json (the prompt). Safe to run again: it skips what is there.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse ${1:-3170ed33b25739852fdc01e2ad2d18bf046d89a6})
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1385; Q=$D/t1342; T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/jit $R/frames
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then
  rm -rf $R/dit_cache.new; cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
[ -e $R/jit/.from-t1342 ] || { cp -a -n --reflink=auto $Q/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-t1342; }
for f in ex4-first.png ex4-last.png; do
  [ -e $R/frames/$f ] || cp -a --reflink=auto $D/t1315/frames/$f $R/frames/$f
  cmp -s $D/t1315/frames/$f $R/frames/$f || { echo "prep1385: $f differs from task 1315's"; exit 3; }
done
[ -e $R/cases.json ] || cp -a --reflink=auto $D/t1315/cases.json $R/cases.json
cmp -s $D/t1315/cases.json $R/cases.json || { echo "prep1385: cases.json differs from task 1315's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "prep1385 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), ring_joint_sdpa variants $(ls $K/ring_joint_sdpa | wc -l), frames $(ls $R/frames | wc -l)"
