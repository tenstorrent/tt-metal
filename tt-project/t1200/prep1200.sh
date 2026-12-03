#!/bin/bash
# prep1200.sh: task #1200's data folder, CPU only, safe to run again (each part is skipped once it is there).
#   tree-<sha12>          today's origin/ltx-rt head (python only: models, tests), read by the ours jobs
#   tree-main-<sha12>     tt-metal main (second argument, optional), the same folders: the main jobs' python, so
#                         the driver is never copied into another task's build worktree (runm1200.sh)
#   jit-ours, jit-main    own copies of task 1140's and task 1177's kernel caches (a job writes new kernels there)
#   dit_cache-ours-s3hf   the converted leaves the ours jobs read, as links (a copy of task 1186's five link folders);
#                         the transformer leaf's link is added by chain1200.sh once tt-metal main has written the leaf
#   cases.json, frames/ex4-first.png   the request (copies of task 1186's)
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1200; SHA=${1:?ltx-rt commit}; MAINSHA=${2:-}
mkdir -p $R/tmp $R/out $R/frames
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
TM=$R/tree-main-${MAINSHA:0:12}
if [ -n "$MAINSHA" ] && [ ! -e $TM/COMMIT ]; then
  rm -rf $TM.new; mkdir -p $TM.new
  git -C $G archive $MAINSHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $TM.new
  echo $MAINSHA > $TM.new/COMMIT; mv $TM.new $TM
fi
for pair in /home/smarton/fasth3/data/t1140/jit-tip:jit-ours /home/smarton/fasth3/data/t1177/jit-main:jit-main; do
  src=${pair%%:*}; dst=$R/${pair##*:}
  [ -e $dst ] && continue
  rm -rf $dst.new; nice -n 19 cp -a --reflink=auto $src $dst.new; mv $dst.new $dst
done
E=$R/dit_cache-ours-s3hf
if [ ! -e $E/minimax-h3 ]; then
  mkdir -p $E; rm -rf $E/minimax-h3.new
  cp -a /home/smarton/fasth3/data/t1186/dit_cache-ours-s3hf/minimax-h3 $E/minimax-h3.new; mv $E/minimax-h3.new $E/minimax-h3
fi
[ -e $R/cases.json ] || cp /home/smarton/fasth3/data/t1186/cases.json $R/cases.json
[ -e $R/frames/ex4-first.png ] || cp /home/smarton/fasth3/data/t1186/frames/ex4-first.png $R/frames/ex4-first.png
for l in $E/minimax-h3/*/*; do [ -e "$l" ] || { echo "PREP broken link $l"; exit 3; }; done
echo "PREP ok: $(ls $R | tr '\n' ' ')"
