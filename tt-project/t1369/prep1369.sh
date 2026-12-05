#!/bin/bash
# prep1369.sh: stage /home/smarton/fasth3/data/t1369 for task #1369's blx04 jobs (CPU only, no device).
# The tree is this task's head 9c0abb1b68b5 (ltx-rt 5a0f0eada81f + the first-latent hold's `full` value), taken from
# git; the weight cache is a reflink copy of task 1356's and the kernel cache hard links of task 1356's (the same
# build, worktree t1140-land); the start picture and cases.json are task 1356's, compared byte for byte.
# Task 1356's folder is only read. Safe to run again: a finished part is kept.
set -euo pipefail
SHA=9c0abb1b68b5ceaad3a3ed1ecd6dcebf84764e2f
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1369; Q=/home/smarton/fasth3/data/t1356
G=$P/worktrees/t1369
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1369: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    mkdir $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1369 the tree is not $SHA"; exit 3; }
grep -q '^FIRST_LATENT_HOLD_ENV = ' $T/models/tt_dit/pipelines/minimax_h3/policy.py || { echo "PREP1369 the tree has no hold switch"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1369: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }
    mkdir -p $R/dit_cache.new/minimax-h3
    for d in $Q/dit_cache/minimax-h3/*; do  # every module but Mystic's transformer, which no clip here loads
        case $d in *v1tm025*) continue ;; esac
        cp -a --reflink=auto $d $R/dit_cache.new/minimax-h3/
    done
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
# the marker says the linking ended: a stopped run links again (no file is written over: -n)
if [ ! -e $R/jit.linked ]; then
    cp -al -n $Q/jit/. $R/jit/
    find $R/jit -maxdepth 1 -name '.from-*' -delete
    date -u +%FT%TZ > $R/jit.linked; echo "PREP1369 jit linked: $(find $R/jit -type f | wc -l) files"
fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
cmp -s $R/cases.json $Q/cases.json || { echo "PREP1369 cases.json is not task 1356's"; exit 3; }
for f in ex4-first.png ex4-last.png ex4-ref.png ex1-first.png; do
    [ -e $R/frames/$f ] || { cp $Q/frames/$f $R/frames/$f.tmp && mv $R/frames/$f.tmp $R/frames/$f; }
    cmp -s $R/frames/$f $Q/frames/$f || { echo "PREP1369 $f is not task 1356's"; exit 3; }
done
cmp -s $R/frames/ex4-first.png /home/smarton/fasth3/data/t1280/frames/ex4-first.png || { echo "PREP1369 the start picture is not task 1280's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1369 broken link"; exit 3; }
echo "PREP1369 ok $T; start picture sha256 $(sha256sum < $R/frames/ex4-first.png | cut -c1-16)"
