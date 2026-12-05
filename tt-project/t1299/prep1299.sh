#!/bin/bash
# prep1299.sh <commit of the head to land>: the data folder of task #1299 (CPU only, safe to rerun).
#   tree-<sha12>/   python tree of the commit, archived from this task's worktree (the built libraries come from task
#                   1140's worktree t1140-land: run1299.sh checks that ttnn and tt_metal do not differ)
#   dit_cache       a reflink copy of task 1205's (base H3 with its LightX2V leaf, text encoder, VAE, audio, vision
#                   tower), locks removed
#   jit             kernel cache of our own (run1299.sh seeds it from task 1200's cache of the same build)
#   frames, cases.json  task 1284's, as job 551 used them (copies)
set -eo pipefail
SHA=$1
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1299
R=/home/smarton/fasth3/data/t1299; Q=/home/smarton/fasth3/data/t1205; F=/home/smarton/fasth3/data/t1284
[ ${#SHA} = 40 ] || { echo "usage: prep1299.sh <40-char commit>"; exit 2; }
mkdir -p $R/tmp $R/frames $R/out $R/jit $R/L $R/page
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then
    rm -rf $R/dit_cache.new
    cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
for f in frames/ex4-first.png frames/ex4-last.png cases.json; do
    [ -e $R/$f ] || { cp -a $F/$f $R/$f.tmp; mv $R/$f.tmp $R/$f; }
    cmp -s $F/$f $R/$f || { echo "PREP1299 $f differs from task 1284's"; exit 3; }
done
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1299 broken link"; exit 3; }
echo "PREP1299 ok $T"
