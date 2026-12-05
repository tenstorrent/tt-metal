#!/bin/bash
# prep1317.sh: the data folder of task #1317 (CPU only, safe to rerun). Nothing under task 1302's folder is changed.
#   tree-f08d45a1ebf1/    python tree of our last ltx-rt landing, a copy (reflink) of task #1302's checked copy (the
#                         built libraries come from task 1140's worktree t1140-land; the head changes no C++)
#   dit_cache/minimax-h3  a copy of task #1302's folder: links to the v1t leaf, text encoder, VAE decoder and
#                         encoder, audio, vision tower. No job builds a weight leaf.
#   jit                   kernel cache of our own, copied (reflink) from task #1302's, same build
#   frames/ex4-first.png  the start picture of tasks 1253, 1280 and 1302 (chat-int's ex4 first.jpg through serving's
#                         cover_crop), sha256 fa775f75695c...
#   cases.json            task #1302's (ex4 = the video half of chat-int's prompt, the one task 1280 rendered)
set -eo pipefail
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
R=/home/smarton/fasth3/data/t1317; Q=/home/smarton/fasth3/data/t1302
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}; TQ=$Q/tree-${SHA:0:12}
[ "$(cat $TQ/COMMIT)" = "$SHA" ] || { echo "PREP1317 task 1302's tree is not $SHA"; exit 3; }
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1317: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $TQ $T.new
    find $T.new/models/tt_dit/tests/models/minimax_h3 -maxdepth 1 -name 'drive_t*' -delete
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1317 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1317: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }; cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
# the marker says the copy ended: a stopped copy is made again whole (same build, same files)
if [ ! -e $R/jit.copied ]; then cp -a --reflink=auto $Q/jit/. $R/jit/; date -u +%FT%TZ > $R/jit.copied; echo "PREP1317 jit copied: $(find $R/jit -type f | wc -l) files"; fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
cmp -s $R/cases.json $Q/cases.json || { echo "PREP1317 cases.json is not task 1302's"; exit 3; }
F=frames/ex4-first.png; FQ=frames/ex4-first-1344x768.png
[ -e $R/$F ] || { cp $Q/$FQ $R/$F.tmp && mv $R/$F.tmp $R/$F; }
cmp -s $R/$F $Q/$FQ || { echo "PREP1317 the start picture is not task 1302's"; exit 3; }
cmp -s $R/$F /home/smarton/fasth3/data/t1280/frames/ex4-first.png || { echo "PREP1317 the start picture is not task 1280's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1317 broken link"; exit 3; }
echo "PREP1317 ok $T; start picture sha256 $(sha256sum < $R/$F | cut -c1-16)"
