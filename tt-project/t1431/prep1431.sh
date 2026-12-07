#!/bin/bash
# prep1431.sh: stage task #1431's data folder (CPU only, reflink copies; run through harness/bin/fasth3-cpu).
# The tree copy of the ltx-rt tip 74d30a3909cd, task 1427's weights cache (the v1t and v1tm025 leaves serving's
# load uses) and kernel cache (same tree and build), task 1369's kernel cache on top (the two-pass kernels, same
# build hash), and task 1369's cases.json and frames (hedgehog ex4), byte for byte.
# Safe to run again: it skips what is there.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse 74d30a3909cd)
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1431; T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/jit
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then
  rm -rf $R/dit_cache.new; cp -a --reflink=auto $D/t1427/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
[ -e $R/jit/.from-t1427 ] || { cp -a -n --reflink=auto $D/t1427/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-t1427; }
[ -e $R/jit/.from-t1369 ] || { cp -a -n --reflink=auto $D/t1369/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-t1369; }
[ -e $R/cases.json ] || { cp -a $D/t1369/cases.json $R/cases.json.new; mv $R/cases.json.new $R/cases.json; }
[ -d $R/frames ] || { rm -rf $R/frames.new; cp -a --reflink=auto $D/t1369/frames $R/frames.new; mv $R/frames.new $R/frames; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "prep1431 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), ring_joint_sdpa variants $(ls $K/ring_joint_sdpa | wc -l), leaves $(ls $R/dit_cache/minimax-h3 | wc -l), frames $(ls $R/frames | tr '\n' ' '), cases $(sha256sum $R/cases.json | cut -c1-12)"
