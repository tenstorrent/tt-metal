#!/bin/bash
# prep1342.sh: stage task #1342's inputs under /home/smarton/fasth3/data/t1342 (CPU only, no device):
#   tree-1f60777b73a1  the Python tree of ltx-rt's head 1f60777b73a1 (git archive; it runs on task 1140's build)
#   dit_cache          a reflink copy of task 1302's weights cache (locks removed), read by the jobs
#   jit                the kernel cache: task 1302's, then no-clobber merges of other tasks' (Sol kernels, if any)
#   frames, casesf.json  the ex4 pictures and prompts of task 1236
# Nothing of another task is changed. A rerun keeps what is there.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse 1f60777b73a1)
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1342; Q=$D/t1316; [ -d $Q/dit_cache ] || Q=$D/t1302; T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/jit
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then
  rm -rf $R/dit_cache.new; cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
for t in t1316 t1302 t1297 t1253 t1280 t1230 t1236 t1249 t1299 t1284; do
  [ -d $D/$t/jit ] || continue
  [ -e $R/jit/.from-$t ] || { cp -a -n --reflink=auto $D/$t/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-$t; }
done
[ -d $R/frames ] || cp -a --reflink=auto $D/t1236/frames $R/frames
[ -e $R/casesf.json ] || cp -a --reflink=auto $D/t1236/casesf.json $R/casesf.json
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "prep1342 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), ring_joint_sdpa variants $(ls $K/ring_joint_sdpa | wc -l), frames $(ls $R/frames | wc -l)"
