#!/bin/bash
# prep1324.sh: the data folder of task #1324 (CPU only, safe to rerun). Nothing under another task's folder is changed.
#   tree-f08d45a1ebf1/    python tree of our last ltx-rt landing, a copy (reflink) of task #1317's checked copy (the
#                         built libraries come from task 1140's worktree t1140-land; the head changes no C++)
#   dit_cache/minimax-h3  a copy of task #1317's folder: links to the v1t leaf, text encoder, VAE decoder and
#                         encoder, audio, vision tower. No job builds a weight leaf.
#   jit                   kernel cache of our own: HARD LINKS to the files of task #1316's (the stream shapes) and
#                         task #1317's (the start-picture and 896x512 shapes), same build. Hard links, not copies:
#                         the data folder's stop line (1140 G, update of 04:46 PST 12-05) is read with du, which
#                         counts a hard-linked file once. A kernel a job builds is a new file in this folder.
#   frames/               ex4-first.png (= tasks 1280 and 1317), ex4-last.png, ex4-ref.png, ex1-first.png: task #1316's
#   casesf.json           task #1316's (stream jobs 720 and 722); cases.json: task #1317's. ex4 is the same in both.
set -eo pipefail
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
R=/home/smarton/fasth3/data/t1324; Q=/home/smarton/fasth3/data/t1317; S=/home/smarton/fasth3/data/t1316
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}; TQ=$Q/tree-${SHA:0:12}
[ "$(cat $TQ/COMMIT)" = "$SHA" ] || { echo "PREP1324 task 1317's tree is not $SHA"; exit 3; }
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1324: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $TQ $T.new
    find $T.new/models/tt_dit/tests/models/minimax_h3 -maxdepth 1 -name 'drive_t*' -delete
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1324 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1324: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
# the marker says the linking ended: a stopped run links again (no file is written over: -n)
if [ ! -e $R/jit.linked ]; then
    cp -al -n $Q/jit/. $R/jit/; cp -al -n $S/jit/. $R/jit/
    find $R/jit -maxdepth 1 -name '.from-*' -delete
    date -u +%FT%TZ > $R/jit.linked; echo "PREP1324 jit linked: $(find $R/jit -type f | wc -l) files"
fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
[ -e $R/casesf.json ] || cp $S/casesf.json $R/casesf.json
cmp -s $R/cases.json $Q/cases.json || { echo "PREP1324 cases.json is not task 1317's"; exit 3; }
cmp -s $R/casesf.json $S/casesf.json || { echo "PREP1324 casesf.json is not task 1316's"; exit 3; }
for f in ex4-first.png ex4-last.png ex4-ref.png ex1-first.png; do
    [ -e $R/frames/$f ] || { cp $S/frames/$f $R/frames/$f.tmp && mv $R/frames/$f.tmp $R/frames/$f; }
    cmp -s $R/frames/$f $S/frames/$f || { echo "PREP1324 $f is not task 1316's"; exit 3; }
done
cmp -s $R/frames/ex4-first.png /home/smarton/fasth3/data/t1280/frames/ex4-first.png || { echo "PREP1324 the start picture is not task 1280's"; exit 3; }
cmp -s $R/frames/ex4-first.png $Q/frames/ex4-first.png || { echo "PREP1324 the start picture is not task 1317's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1324 broken link"; exit 3; }
echo "PREP1324 ok $T; start picture sha256 $(sha256sum < $R/frames/ex4-first.png | cut -c1-16); last picture sha256 $(sha256sum < $R/frames/ex4-last.png | cut -c1-16)"
