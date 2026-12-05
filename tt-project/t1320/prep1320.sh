#!/bin/bash
# prep1320.sh: the data folder of task #1320 for its one device job (CPU only, safe to rerun). Nothing under the
# folders of tasks 1316 and 1317 is changed.
#   tree-1f60777b73a1/    python tree of the ltx-rt tip (the new chunk join), a copy (reflink) of task #1316's checked
#                         copy (blx04 job 720 ran on it; the built libraries come from task 1140's worktree t1140-land)
#   dit_cache/minimax-h3  a copy of task #1316's folder: links to the v1t leaf, text encoder, VAE decoder and
#                         encoder, audio, vision tower. No job builds a weight leaf.
#   jit                   kernel cache of our own, copied (reflink) from task #1317's (start-picture shapes, one and
#                         two passes, same build). One source only: a reflink copy counts in full in a du reading.
#   frames/ex4-first.png  the start picture of tasks 1253, 1280, 1302 and 1317, sha256 fa775f75695c...
#   cases.json            task #1317's (ex4 = the video half of chat-int's prompt)
set -eo pipefail
SHA=1f60777b73a1718de9c4b0f5ce8f29cd6f610751
R=/home/smarton/fasth3/data/t1320; Q=/home/smarton/fasth3/data/t1317; QT=/home/smarton/fasth3/data/t1316
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}; TQ=$QT/tree-${SHA:0:12}
[ "$(cat $TQ/COMMIT)" = "$SHA" ] || { echo "PREP1320 task 1316's tree is not $SHA"; exit 3; }
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1320: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $TQ $T.new
    find $T.new/models/tt_dit/tests/models/minimax_h3 -maxdepth 1 -name 'drive_t*' -delete
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1320 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1320: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }; cp -a --reflink=auto $QT/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
# the marker says the copy ended: a stopped copy is made again whole (same build, same files)
if [ ! -e $R/jit.copied ]; then cp -a --reflink=auto $Q/jit/. $R/jit/; date -u +%FT%TZ > $R/jit.copied; echo "PREP1320 jit copied: $(find $R/jit -type f | wc -l) files"; fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
cmp -s $R/cases.json $Q/cases.json || { echo "PREP1320 cases.json is not task 1317's"; exit 3; }
F=frames/ex4-first.png
[ -e $R/$F ] || { cp $Q/$F $R/$F.tmp && mv $R/$F.tmp $R/$F; }
cmp -s $R/$F $Q/$F || { echo "PREP1320 the start picture is not task 1317's"; exit 3; }
cmp -s $R/$F /home/smarton/fasth3/data/t1280/frames/ex4-first.png || { echo "PREP1320 the start picture is not task 1280's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1320 broken link"; exit 3; }
echo "PREP1320 ok $T; start picture sha256 $(sha256sum < $R/$F | cut -c1-16)"
