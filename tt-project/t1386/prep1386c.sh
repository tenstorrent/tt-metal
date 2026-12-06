#!/bin/bash
# prep1386c.sh: stage step 1c's data under task 1386's folder (CPU only, reflink copies; run through
# harness/bin/fasth3-cpu). A copy of task 1380's prep1380.sh with the names changed: my own tree copy of the ltx-rt
# head 17a93d75a765 (the job writes its driver copy into it, so never task 1380's), task 1380's weights cache without
# the v1t leaf, its kernel cache, and a cmp of the pictures and cases.json against task 1380's. Safe to run again.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse 17a93d75a765)
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1386; Q=$D/t1380; T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/frames
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -d $R/dit_cache-mys ]; then
  rm -rf $R/dit_cache-mys.new; mkdir -p $R/dit_cache-mys.new/minimax-h3
  for d in $Q/dit_cache/minimax-h3/*; do
    case $(basename $d) in comfy_pruned_v1t_*) continue ;; esac
    cp -a --reflink=auto $d $R/dit_cache-mys.new/minimax-h3/
  done
  find $R/dit_cache-mys.new -name '*.lock' -delete; mv $R/dit_cache-mys.new $R/dit_cache-mys
fi
if [ ! -e $R/jit-17a9/.from-t1380 ]; then
  rm -rf $R/jit-17a9.new; cp -a --reflink=auto $Q/jit $R/jit-17a9.new
  touch $R/jit-17a9.new/.from-t1380; rm -rf $R/jit-17a9; mv $R/jit-17a9.new $R/jit-17a9
fi
for f in ex4-first.png ex4-last.png; do
  [ -e $R/frames/$f ] || cp -a --reflink=auto $Q/frames/$f $R/frames/$f
  cmp -s $Q/frames/$f $R/frames/$f || { echo "prep1386c: $f differs from task 1380's"; exit 3; }
done
[ -e $R/cases-17a9.json ] || cp -a --reflink=auto $Q/cases.json $R/cases-17a9.json
cmp -s $Q/cases.json $R/cases-17a9.json || { echo "prep1386c: cases-17a9.json differs from task 1380's cases.json"; exit 3; }
[ -z "$(find $R/dit_cache-mys -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "prep1386c: broken link under the cache"; exit 3; }
echo "prep1386c ok: $T, $(ls $R/dit_cache-mys/minimax-h3 | wc -l) cache folders, $(ls $R/jit-17a9 | wc -l) jit entries"
