#!/bin/bash
# prep1321.sh: the data folder of task #1321 (CPU only, safe to rerun). Nothing under another task's folder is changed.
#   tree-1f60777b73a1/    python tree of ltx-rt 1f60777b73a1 (job 707's tree; the tip a7d5d4bbed62 differs in one test
#                         file only), a reflink copy of task #1316's checked copy (the built libraries come from task
#                         1140's worktree t1140-land: run1321.sh checks that ttnn and tt_metal do not differ)
#   dit_cache/minimax-h3  a copy of task #1267's folder: links to the LightX2V v1.3 leaf, text encoder, VAE decoder and
#                         encoder, audio, vision tower. No job of the v1.3 arm builds a weight leaf.
#   jit                   kernel cache of our own, copied (reflink) from task #1316's, same build
#   frames, cases.json    task #1299's, as job 707 used them (copies, compared)
set -eo pipefail
SHA=1f60777b73a1718de9c4b0f5ce8f29cd6f610751
R=/home/smarton/fasth3/data/t1321; Q=/home/smarton/fasth3/data/t1316; C=/home/smarton/fasth3/data/t1267; F=/home/smarton/fasth3/data/t1299
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}; TQ=$Q/tree-${SHA:0:12}
[ "$(cat $TQ/COMMIT)" = "$SHA" ] || { echo "PREP1321 task 1316's tree is not $SHA"; exit 3; }
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1321: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $TQ $T.new
    find $T.new/models/tt_dit/tests/models/minimax_h3 -maxdepth 1 -name 'drive_t*' -delete
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1321 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1321: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $C/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
# the marker says the copy ended: a stopped copy is made again whole (same build, same files)
if [ ! -e $R/jit.copied ]; then cp -a --reflink=auto $Q/jit/. $R/jit/; date -u +%FT%TZ > $R/jit.copied; echo "PREP1321 jit copied: $(find $R/jit -type f | wc -l) files"; fi
for f in frames/ex4-first.png frames/ex4-last.png cases.json; do
    [ -e $R/$f ] || { cp $F/$f $R/$f.tmp && mv $R/$f.tmp $R/$f; }
    cmp -s $F/$f $R/$f || { echo "PREP1321 $f differs from task 1299's"; exit 3; }
done
cmp -s $R/frames/ex4-first.png /home/smarton/fasth3/data/t1280/frames/ex4-first.png || { echo "PREP1321 the start picture is not task 1280's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1321 broken link"; exit 3; }
echo "PREP1321 ok $T; start picture sha256 $(sha256sum < $R/frames/ex4-first.png | cut -c1-16)"
