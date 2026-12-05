#!/bin/bash
# prep1356.sh: the data folder of task #1356 (CPU only, safe to rerun). Nothing under another task's folder is changed.
#   tree-f08d45a1ebf1/    python tree of task #1324's control clips, a copy (reflink) of task 1324's checked copy, plus
#                         this task's switch alone: switch-f08d.patch (beside this script) on the pipeline file; its
#                         sha256 is kept in the tree as T1356.patch.sha256. The built libraries come from task 1140's
#                         worktree t1140-land (the switch changes no C++).
#   dit_cache/minimax-h3  a copy of task 1324's folder: links to the v1t leaf, text encoder, VAE decoder and
#                         encoder, audio, vision tower. No job builds a weight leaf.
#   jit                   kernel cache of our own: HARD LINKS to the files of task 1324's (same build; it holds the
#                         896x512 and two-pass shapes). A kernel a job builds is a new file in this folder.
#   frames/, cases.json   task 1324's (the same bytes as tasks 1280, 1316 and 1317).
set -eo pipefail
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
R=/home/smarton/fasth3/data/t1356; Q=/home/smarton/fasth3/data/t1324
D=$(cd "$(dirname "$0")" && pwd); PATCH=$D/switch-f08d.patch
F=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}; TQ=$Q/tree-${SHA:0:12}
[ "$(cat $TQ/COMMIT)" = "$SHA" ] || { echo "PREP1356 task 1324's tree is not $SHA"; exit 3; }
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1356: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $TQ $T.new
    find $T.new/models/tt_dit/tests/models/minimax_h3 -maxdepth 1 -name 'drive_t*' -delete
    # the patched file is a new file: the copy shares no inode with task 1324's
    cp $TQ/$F $T.new/$F.t1356 && mv $T.new/$F.t1356 $T.new/$F
    patch -p1 --no-backup-if-mismatch -d $T.new < $PATCH
    sha256sum < $PATCH | cut -d' ' -f1 > $T.new/T1356.patch.sha256
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1356 the tree is not $SHA"; exit 3; }
[ "$(cat $T/T1356.patch.sha256)" = "$(sha256sum < $PATCH | cut -d' ' -f1)" ] || { echo "PREP1356 the tree's patch is not $PATCH"; exit 3; }
# the tree differs from task 1324's in the pipeline file alone, and there by the patch alone
[ "$(diff -rq -x __pycache__ -x T1356.patch.sha256 -x 'drive_t*' $TQ $T | grep -c .)" = 1 ] || { echo "PREP1356 the tree differs from task 1324's in more than one file"; exit 3; }
[ "$(diff -u $TQ/$F $T/$F | tail -n +3 | sha256sum)" = "$(tail -n +3 $PATCH | sha256sum)" ] || { echo "PREP1356 the pipeline file differs by more than the patch"; exit 3; }
! grep -q LOWRES_KEYFRAME_CLEAN $TQ/$F || { echo "PREP1356 task 1324's tree is changed"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1356: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
# the marker says the linking ended: a stopped run links again (no file is written over: -n)
if [ ! -e $R/jit.linked ]; then
    cp -al -n $Q/jit/. $R/jit/
    find $R/jit -maxdepth 1 -name '.from-*' -delete
    date -u +%FT%TZ > $R/jit.linked; echo "PREP1356 jit linked: $(find $R/jit -type f | wc -l) files"
fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
cmp -s $R/cases.json $Q/cases.json || { echo "PREP1356 cases.json is not task 1324's"; exit 3; }
for f in ex4-first.png ex4-last.png ex4-ref.png ex1-first.png; do
    [ -e $R/frames/$f ] || { cp $Q/frames/$f $R/frames/$f.tmp && mv $R/frames/$f.tmp $R/frames/$f; }
    cmp -s $R/frames/$f $Q/frames/$f || { echo "PREP1356 $f is not task 1324's"; exit 3; }
done
cmp -s $R/frames/ex4-first.png /home/smarton/fasth3/data/t1280/frames/ex4-first.png || { echo "PREP1356 the start picture is not task 1280's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1356 broken link"; exit 3; }
echo "PREP1356 ok $T; patch sha256 $(cut -c1-16 $T/T1356.patch.sha256); start picture sha256 $(sha256sum < $R/frames/ex4-first.png | cut -c1-16)"
