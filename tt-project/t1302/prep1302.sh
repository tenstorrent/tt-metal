#!/bin/bash
# prep1302.sh: the data folder of task #1302 (CPU only, safe to rerun). Nothing under task 1253's folder is changed.
#   tree-f08d45a1ebf1/    python tree of the head this task lands (the built libraries come from task 1140's worktree
#                         t1140-land; the head changes no C++)
#   dit_cache/minimax-h3  a copy of task #1253's folder: links to the v1tm025 leaf, text encoder, VAE decoder and
#                         encoder, audio, vision tower. No job builds a weight leaf.
#   jit                   kernel cache of our own, copied (reflink) from task #1253's, same build
#   frames/ex4-first-1344x768.png  task #1253's start picture (chat-int's ex4 first.jpg through serving's cover_crop)
#   cases.json            task #1253's (ex4 = the video half of chat-int's prompt)
set -eo pipefail
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1302
R=/home/smarton/fasth3/data/t1302; Q=/home/smarton/fasth3/data/t1253
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1302: $T.new is left from a stopped run: move it away first" >&2; exit 4; }; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1302 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1302: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }; cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
if [ -z "$(ls -A $R/jit)" ]; then cp -a --reflink=auto $Q/jit/. $R/jit/; echo "PREP1302 jit copied: $(find $R/jit -type f | wc -l) files"; fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
cmp -s $R/cases.json $Q/cases.json || { echo "PREP1302 cases.json is not task 1253's"; exit 3; }
F=frames/ex4-first-1344x768.png
[ -e $R/$F ] || { cp $Q/$F $R/$F.tmp && mv $R/$F.tmp $R/$F; }
cmp -s $R/$F $Q/$F || { echo "PREP1302 the start picture is not task 1253's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1302 broken link"; exit 3; }
echo "PREP1302 ok $T; start picture sha256 $(sha256sum < $R/$F | cut -c1-16)"
