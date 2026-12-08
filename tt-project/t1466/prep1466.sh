#!/bin/bash
# prep1466.sh: stage task #1466's data folder (CPU only; run through harness/bin/fasth3-cpu).
# Only the tree copy of the ltx-rt commit 1f60777b73a1 of task 1342's twin (models, tests and the pytest files, from
# git) and the folders the job writes (tmp, out). The weights cache, the kernel cache and the authors' per-forward
# files are task 1342's, read in place under /home/smarton/fasth3/data/t1342 (ledger record 7394).
# Safe to run again: it skips what is there.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1466; C=$D/t1342
SHA=$(git -C $G rev-parse 1f60777b73a1718de9c4b0f5ce8f29cd6f610751^{commit})
T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
for f in $C/ref/ex4-s44-f22-card/p1-x-in-7-video.npy $C/ref/ex4-s44-f22-card/p2-x0-2-video.npy $C/ref/ex4-s44-f22-card/start-picture.png \
  $C/dit_cache/minimax-h3 $C/jit $C/out/full/full-card.p1.npy; do
  [ -e $f ] || { echo "prep1466: task 1342's $f is missing"; exit 3; }
done
echo "prep1466 ok: tree $(cat $T/COMMIT), task 1342's reference files $(ls $C/ref/ex4-s44-f22-card | wc -l), cache leaves $(ls $C/dit_cache/minimax-h3 | wc -l)"
