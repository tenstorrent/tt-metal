#!/bin/bash
# prep1329.sh: stage task #1329's inputs under /home/smarton/fasth3/data/t1329 (CPU only, no device):
#   tree-c03c0c2ef67d  the Python tree of this task's head c03c0c2ef67d (git archive; it runs on task 1140's build)
#   dit_cache, jit, frames, casesf.json  reflink copies of task 1316's (weights cache without locks, kernel cache,
#                      the ex4 pictures and prompts)
# Nothing of another task is changed. A rerun keeps what is there. A second argument stages one more tree.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1329; Q=$D/t1316
SHA=$(git -C $G rev-parse "${1:-c03c0c2ef67dc97e1e5750dfd2bd50090526e050}^{commit}"); T=$R/tree-${SHA:0:12}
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
[ -e $R/jit/.from-t1316 ] || { cp -a -n --reflink=auto $Q/jit/. $R/jit/ 2>/dev/null || true; touch $R/jit/.from-t1316; }
[ -d $R/frames ] || cp -a --reflink=auto $Q/frames $R/frames
[ -e $R/casesf.json ] || cp -a --reflink=auto $Q/casesf.json $R/casesf.json
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
K=$(ls -d $R/jit/tt-metal-cache*/kernels | head -1)
echo "prep1329 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), frames $(ls $R/frames | wc -l)"
