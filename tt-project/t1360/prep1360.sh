#!/bin/bash
# prep1360.sh: the data folder of task #1360 (CPU only, safe to rerun). Nothing under another task's folder is changed.
#   tree-f08d45a1ebf1/    python tree of our last ltx-rt landing, a copy (reflink) of task #1324's checked copy (the
#                         built libraries come from task 1140's worktree t1140-land; the head changes no C++)
#   dit_cache/minimax-h3  a copy of task #1324's folder: links to the v1tm025 leaf (the Mystic 0.25 file, built by
#                         task 1302), text encoder, VAE decoder and encoder, audio, vision tower. No job builds a leaf.
#   jit                   kernel cache of our own: HARD LINKS to the files of task #1324's (start-picture, 896x512 and
#                         stream shapes), same build. Hard links, not copies: du counts a hard-linked file once.
#   frames/               ex4-first.png (= task 1302's ex4-first-1344x768.png), ex4-last.png, ex4-ref.png,
#                         ex1-first.png: task #1324's
#   cases.json            task #1324's (= task 1302's, byte for byte)
set -eo pipefail
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
R=/home/smarton/fasth3/data/t1360; Q=/home/smarton/fasth3/data/t1324
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}; TQ=$Q/tree-${SHA:0:12}
[ "$(cat $TQ/COMMIT)" = "$SHA" ] || { echo "PREP1360 task 1324's tree is not $SHA"; exit 3; }
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1360: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $TQ $T.new
    find $T.new/models/tt_dit/tests/models/minimax_h3 -maxdepth 1 -name 'drive_t*' -delete
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1360 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1360: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
# the marker says the linking ended: a stopped run links again (no file is written over: -n)
if [ ! -e $R/jit.linked ]; then
    cp -al -n $Q/jit/. $R/jit/
    [ ! -d /home/smarton/fasth3/data/t1352/jit ] || cp -al -n /home/smarton/fasth3/data/t1352/jit/. $R/jit/  # what job 006 of task 1352 compiled
    find $R/jit -maxdepth 1 -name '.from-*' -delete
    date -u +%FT%TZ > $R/jit.linked; echo "PREP1360 jit linked: $(find $R/jit -type f | wc -l) files"
fi
C=/home/smarton/fasth3/data/t1280  # its cases file has ex4 (the same entry as task 1324's) and ex2
[ -e $R/cases.json ] || cp $C/cases1280.json $R/cases.json
cmp -s $R/cases.json $C/cases1280.json || { echo "PREP1360 cases.json is not task 1280's"; exit 3; }
python3 -I -c "import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); sys.exit(a['ex4']!=b['ex4'])" $R/cases.json $Q/cases.json || { echo "PREP1360 the ex4 case is not task 1324's"; exit 3; }
for f in ex2-first.png ex2-last.png; do
    [ -e $R/frames/$f ] || { cp $C/frames/$f $R/frames/$f.tmp && mv $R/frames/$f.tmp $R/frames/$f; }
    cmp -s $R/frames/$f $C/frames/$f || { echo "PREP1360 $f is not task 1280's"; exit 3; }
done
for f in ex4-first.png ex4-last.png ex4-ref.png ex1-first.png; do
    [ -e $R/frames/$f ] || { cp $Q/frames/$f $R/frames/$f.tmp && mv $R/frames/$f.tmp $R/frames/$f; }
    cmp -s $R/frames/$f $Q/frames/$f || { echo "PREP1360 $f is not task 1324's"; exit 3; }
done
cmp -s $R/frames/ex4-first.png /home/smarton/fasth3/data/t1302/frames/ex4-first-1344x768.png || { echo "PREP1360 the start picture is not task 1302's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1360 broken link"; exit 3; }
echo "PREP1360 ok $T; start picture sha256 $(sha256sum < $R/frames/ex4-first.png | cut -c1-16); last picture sha256 $(sha256sum < $R/frames/ex4-last.png | cut -c1-16)"
