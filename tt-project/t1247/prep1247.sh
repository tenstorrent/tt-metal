#!/bin/bash
# prep1247.sh <ltx-rt commit>: the data folder of task #1247 (CPU only, safe to rerun). A copy of task #1226's
# prep1226.sh; what differs: the sources are task #1226's data folder and, for the kernel cache, task #1205's (task
# #1226's own was deleted), all read only (the tree and cache folders cannot be shared: the run script copies the driver
# into the tree and the loader writes lock files beside the leaves); the pictures and prompts are copied from task
# #1226, not made again; the one kept clip our chain starts from is copied in without its frame dump.
#   tree-<sha12>/         python tree of the commit (the built libraries come from task 1140's worktree t1140-land)
#   dit_cache/minimax-h3  folders of our own holding the same links as task #1226's (the leaves its jobs loaded; read
#                         only): its LightX2V leaf and the others, text encoder, VAE, audio, vision tower. The ref2v leaf
#                         another task built there is left out. No job builds a leaf.
#   jit                   kernel cache of our own, copied (reflink) from task #1205's, same build
#   frames/ex4-first.png, ex4-last.png, ex6-first.png  task #1226's pictures, byte for byte
#   cases.json            task #1226's (ex4, ex6 = the video half of chat-int's prompts)
#   out/lxhc/             task #1226's kept clip lxhc-ex6_a-k1 (as served, seed 44) without its yuv: our chain's clip 2
#                         starts from its client frame, which is kept
set -eo pipefail
SHA=$1
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project
R=/home/smarton/fasth3/data/t1247; Q=/home/smarton/fasth3/data/t1226; J=/home/smarton/fasth3/data/t1205/jit
[ ${#SHA} = 40 ] || { echo "usage: prep1247.sh <40-char commit>"; exit 2; }
[ "$(cat $Q/tree-${SHA:0:12}/COMMIT)" = "$SHA" ] || { echo "PREP1247 task 1226's tree is not $SHA"; exit 3; }
mkdir -p $R/tmp $R/frames $R/out/lxhc $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
# the same python files as the tree task 1226's jobs ran (job copies of a driver and run-time folders left out)
diff -rq -x '__pycache__' -x 'drive_t12*' -x '.pytest_cache' -x build $Q/tree-${SHA:0:12} $T || { echo "PREP1247 our tree differs from task 1226's"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    rm -rf $R/dit_cache.new; mkdir -p $R/dit_cache.new/minimax-h3
    for leaf in $Q/dit_cache/minimax-h3/*; do
        case $(basename $leaf) in comfy_pruned*|transformer_ref_*) continue ;; esac
        cp -a --reflink=auto $leaf $R/dit_cache.new/minimax-h3/
    done
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
if [ -z "$(ls -A $R/jit)" ]; then cp -a --reflink=auto $J/. $R/jit/; echo "PREP1247 jit copied: $(find $R/jit -type f | wc -l) files"; fi
for f in frames/ex4-first.png frames/ex4-last.png frames/ex6-first.png cases.json; do
    [ -e $R/$f ] || { cp -a --reflink=auto $Q/$f $R/$f.tmp && mv $R/$f.tmp $R/$f; }
    cmp -s $Q/$f $R/$f || { echo "PREP1247 $f is not task 1226's"; exit 3; }
done
for c in lxhc-ex6_a-k1; do
    [ -e $R/out/lxhc/$c.json ] && continue
    for e in aud.npy rows.npy enc.npy start.png pin.png client.mp4 client.png json; do  # json last: a clip is kept once its json is there
        cp -a --reflink=auto $Q/out/lxhc/$c.$e $R/out/lxhc/$c.$e.tmp && mv $R/out/lxhc/$c.$e.tmp $R/out/lxhc/$c.$e
    done
    echo "PREP1247 clip $c copied from task 1226 (no yuv)"
done
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1247 broken link"; exit 3; }
echo "PREP1247 ok $T"
