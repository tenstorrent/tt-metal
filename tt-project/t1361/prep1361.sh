#!/bin/bash
# prep1361.sh: the job data of task #1361 (CPU only, safe to rerun). A copy of task #1352's prep1352.sh with the names
# changed and task #1352's folder as the source. Nothing under another task's folder is changed, and nothing of this
# task's own measurement folders (lists, m1, m2, strips, run_m23.sh) is touched.
#   tree-f08d45a1ebf1/    python tree of our last ltx-rt landing, a copy (reflink) of task #1352's checked copy (the
#                         built libraries come from task 1140's worktree t1140-land; the head changes no C++)
#   dit_cache/minimax-h3  a copy of task #1352's folder: links to the v1tm025 leaf (Mystic 0.25) and the v1t leaf
#                         (ErosMax), text encoder, VAE decoder and encoder, audio, vision tower. No job builds a leaf.
#                         A transformer leaf task #1352's folder lacks is taken the same way from task #1324's.
#   jit                   kernel cache of our own: HARD LINKS to the files of task #1352's (start-picture, 896x512 and
#                         stream shapes), same build. Hard links, not copies: du counts a hard-linked file once.
#   frames/               ex4-first.png (= task 1302's ex4-first-1344x768.png), ex4-last.png, ex4-ref.png,
#                         ex1-first.png: task #1352's
#   cases.json            task #1352's (= task 1302's, byte for byte)
#   out/v1tm025/          seeded with copies (reflink, never hard links, never moves) of the clips task #1352 kept
#                         (out/v1tm025/v1tm025-*) and of task #1334's control clips: C = 8 + 3 as served (f8-2p seeds
#                         44, 42, 43, with the .small.npy the driver's arm sl reads) and D = one pass dense (f8-eu
#                         seeds 42, 43). SEEDED.txt there names each seeded file's source. A file that is there stays.
set -eo pipefail
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
R=/home/smarton/fasth3/data/t1361; Q=/home/smarton/fasth3/data/t1352; Q24=/home/smarton/fasth3/data/t1324
C34=/home/smarton/fasth3/data/t1334/out/v1tm025
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}; TQ=$Q/tree-${SHA:0:12}
[ "$(cat $TQ/COMMIT)" = "$SHA" ] || { echo "PREP1361 task 1352's tree is not $SHA"; exit 3; }
if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "PREP1361: $T.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $TQ $T.new
    find $T.new/models/tt_dit/tests/models/minimax_h3 -maxdepth 1 -name 'drive_t*' -delete
    mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "PREP1361 the tree is not $SHA"; exit 3; }
if [ ! -d $R/dit_cache ]; then
    [ ! -e $R/dit_cache.new ] || { echo "PREP1361: $R/dit_cache.new is left from a stopped run: move it away first" >&2; exit 4; }
    cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
# both transformer leaves: Mystic 0.25 (v1tm025) and ErosMax (v1t)
for stem in v1tm025 v1t; do
    leaf=minimax-h3/comfy_pruned_${stem}_$(stat -Lc %s /home/sulphur/models/v1/$stem.safetensors)_resident_adaln
    if [ ! -e $R/dit_cache/$leaf/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ]; then
        [ -e $Q24/dit_cache/$leaf/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || { echo "PREP1361 no $stem leaf under $Q or $Q24"; exit 3; }
        [ ! -e $R/dit_cache/$leaf ] && [ ! -e $R/dit_cache/$leaf.new ] || { echo "PREP1361: $R/dit_cache/$leaf is there without its cache_dict.json: move it away first" >&2; exit 4; }
        cp -a --reflink=auto $Q24/dit_cache/$leaf $R/dit_cache/$leaf.new
        find $R/dit_cache/$leaf.new -name '*.lock' -delete; mv $R/dit_cache/$leaf.new $R/dit_cache/$leaf
        echo "PREP1361 the $stem leaf is task 1324's"
    fi
    [ -e $R/dit_cache/$leaf/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || { echo "PREP1361 no $stem leaf"; exit 3; }
done
# the marker says the linking ended: a stopped run links again (no file is written over: -n)
if [ ! -e $R/jit.linked ]; then
    cp -al -n $Q/jit/. $R/jit/
    find $R/jit -maxdepth 1 -name '.from-*' -delete
    date -u +%FT%TZ > $R/jit.linked; echo "PREP1361 jit linked: $(find $R/jit -type f | wc -l) files"
fi
[ -e $R/cases.json ] || cp $Q/cases.json $R/cases.json
cmp -s $R/cases.json $Q/cases.json || { echo "PREP1361 cases.json is not task 1352's"; exit 3; }
cmp -s $R/cases.json /home/smarton/fasth3/data/t1302/cases.json || { echo "PREP1361 cases.json is not task 1302's"; exit 3; }
for f in ex4-first.png ex4-last.png ex4-ref.png ex1-first.png; do
    [ -e $R/frames/$f ] || { cp $Q/frames/$f $R/frames/$f.tmp && mv $R/frames/$f.tmp $R/frames/$f; }
    cmp -s $R/frames/$f $Q/frames/$f || { echo "PREP1361 $f is not task 1352's"; exit 3; }
done
cmp -s $R/frames/ex4-first.png /home/smarton/fasth3/data/t1302/frames/ex4-first-1344x768.png || { echo "PREP1361 the start picture is not task 1302's"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1361 broken link"; exit 3; }
# the seeded clips: a clip's .json goes in last (the driver takes a clip as kept by its .json); a file that is there stays
O=$R/out/v1tm025; mkdir -p $O; seeded=0
seed() {  # seed <source file>: a copy under the same name, through a temporary name of our own
    local s=$1 d=$O/$(basename "$1")
    [ -e "$d" ] && return 0
    cp -a --reflink=auto "$s" "$d.seed.tmp" && mv "$d.seed.tmp" "$d"
    printf '%s\t%s\n' "$(basename "$s")" "$s" >> $O/SEEDED.txt; seeded=$((seeded + 1))
}
for pass in other json; do
    for s in $Q/out/v1tm025/v1tm025-* $C34/v1tm025-ex4s-10-f8-2p-s4[234].* $C34/v1tm025-ex4s-10-f8-eu-s4[23].*; do
        [ -f "$s" ] || continue
        case "$s" in *.error | *.tmp) continue ;; esac
        case "$s" in *.json) kind=json ;; *) kind=other ;; esac
        [ $kind = $pass ] || continue
        seed "$s"
    done
done
for j in $O/v1tm025-*.json; do
    [ -s "${j%.json}.yuv" ] && [ -s "${j%.json}.aud.npy" ] || { echo "PREP1361 $j has no frames or sound beside it"; exit 3; }
done
echo "PREP1361 seeded $seeded files now; $(ls $O/v1tm025-*.json | wc -l) clips under $O"
echo "PREP1361 ok $T; start picture sha256 $(sha256sum < $R/frames/ex4-first.png | cut -c1-16); last picture sha256 $(sha256sum < $R/frames/ex4-last.png | cut -c1-16)"
