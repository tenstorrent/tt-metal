#!/bin/bash
# prep1372.sh: the job data of task #1372 (CPU only, safe to rerun). A copy of task #1361's prep1361.sh with the names
# changed and task #1361's folder as the source. Nothing under another task's folder is changed.
#   tree-f08d45a1ebf1/    python tree of our last ltx-rt landing, a copy (reflink) of task #1361's checked copy (the
#                         built libraries come from task 1140's worktree t1140-land; the head changes no C++)
#   dit_cache/minimax-h3  a copy of task #1361's folder: links to the v1t leaf (ErosMax, part B), text encoder, VAE
#                         decoder and encoder, audio, vision tower. No part B job builds a leaf.
#   dit_cache-v1nm025/minimax-h3   part A's own cache folder: the same shared leaves (links copied, the float32 VAE
#                         encoder leaf as a reflink copy). The adapter leaf's name carries only the adapter, so the
#                         full ErosMax + Mystic 0.25 folder needs a cache folder of its own; its two transformer
#                         leaves (HyperFlow, LightX2V) are written here by this task's own blx04 jobs.
#   jit                   kernel cache of our own: HARD LINKS to the files of task #1361's, same build.
#   frames/               ex4-first.png, ex4-last.png, ex4-ref.png, ex1-first.png: task #1361's
#   cases.json            task #1361's (= task 1302's, byte for byte)
#   out/v1t/              seeded with copies (reflink) of task #1361's reference clips of blx04 job 040: 4 + 3 as
#                         served (f4-2p seeds 42, 43, 44) and one pass 4 Euler (f4-eu). SEEDED.txt names each source.
# The regular H3 folder of the full file (h3-layout/v1nm025) is built apart, by hybrid1372.sh.
set -eo pipefail
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
R=/home/smarton/fasth3/data/t1372; Q=/home/smarton/fasth3/data/t1361
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}; TQ=$Q/tree-${SHA:0:12}
[ "$(cat $TQ/COMMIT)" = "$SHA" ] || { echo "PREP1372 task 1361's tree is not $SHA"; exit 3; }
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1372: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $TQ $T.new
    find $T.new/models/tt_dit/tests/models/minimax_h3 -maxdepth 1 -name 'drive_t*' -delete
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1372 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1372: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
leaf=minimax-h3/comfy_pruned_v1t_$(stat -Lc %s /home/sulphur/models/v1/v1t.safetensors)_resident_adaln
[ -e $R/dit_cache/$leaf/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || { echo "PREP1372 no v1t leaf"; exit 3; }
# part A's own cache folder: every shared leaf of dit_cache, no transformer leaf
E=$R/dit_cache-v1nm025/minimax-h3
if [ ! -e $R/dit_cache-v1nm025.ready ]; then
    mkdir -p $E
    for d in $R/dit_cache/minimax-h3/*; do
        n=$(basename $d)
        case $n in comfy_pruned_* | transformer*) continue ;; esac
        [ ! -e $E/$n ] || continue
        cp -a --reflink=auto $d $E/$n.new && mv $E/$n.new $E/$n
    done
    find $E -name '*.lock' -delete
    date -u +%FT%TZ > $R/dit_cache-v1nm025.ready
fi
# the marker says the linking ended: a stopped run links again (no file is written over: -n)
if [ ! -e $R/jit.linked ]; then
    cp -al -n $Q/jit/. $R/jit/
    find $R/jit -maxdepth 1 -name '.from-*' -delete
    date -u +%FT%TZ > $R/jit.linked; echo "PREP1372 jit linked: $(find $R/jit -type f | wc -l) files"
fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
cmp -s $R/cases.json $Q/cases.json || { echo "PREP1372 cases.json is not task 1361's"; exit 3; }
cmp -s $R/cases.json /home/smarton/fasth3/data/t1302/cases.json || { echo "PREP1372 cases.json is not task 1302's"; exit 3; }
for f in ex4-first.png ex4-last.png ex4-ref.png ex1-first.png; do
    [ -e $R/frames/$f ] || { cp $Q/frames/$f $R/frames/$f.tmp && mv $R/frames/$f.tmp $R/frames/$f; }
    cmp -s $R/frames/$f $Q/frames/$f || { echo "PREP1372 $f is not task 1361's"; exit 3; }
done
cmp -s $R/frames/ex4-first.png /home/smarton/fasth3/data/t1302/frames/ex4-first-1344x768.png || { echo "PREP1372 the start picture is not task 1302's"; exit 3; }
[ -z "$(find $R/dit_cache $R/dit_cache-v1nm025 -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1372 broken link"; exit 3; }
# the seeded clips: a clip's .json goes in last (the driver takes a clip as kept by its .json); a file that is there stays
O=$R/out/v1t; mkdir -p $O; seeded=0
seed() {  # seed <source file>: a copy under the same name, through a temporary name of our own
    local s=$1 d=$O/$(basename "$1")
    [ -e "$d" ] && return 0
    cp -a --reflink=auto "$s" "$d.seed.tmp" && mv "$d.seed.tmp" "$d"
    printf '%s\t%s\n' "$(basename "$s")" "$s" >> $O/SEEDED.txt; seeded=$((seeded + 1))
}
for pass in other json; do
    for s in $Q/out/v1t/v1t-ex4s-10-f4-2p-s4[234].* $Q/out/v1t/v1t-ex4s-10-f4-eu-s4[234].*; do
        [ -f "$s" ] || continue
        case "$s" in *.error | *.tmp) continue ;; esac
        case "$s" in *.json) kind=json ;; *) kind=other ;; esac
        [ $kind = $pass ] || continue
        seed "$s"
    done
done
for j in $O/v1t-*.json; do
    [ -s "${j%.json}.yuv" ] && [ -s "${j%.json}.aud.npy" ] || { echo "PREP1372 $j has no frames or sound beside it"; exit 3; }
done
echo "PREP1372 seeded $seeded files now; $(ls $O/v1t-*.json | wc -l) clips under $O"
echo "PREP1372 ok $T; start picture sha256 $(sha256sum < $R/frames/ex4-first.png | cut -c1-16); last picture sha256 $(sha256sum < $R/frames/ex4-last.png | cut -c1-16)"
