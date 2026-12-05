#!/bin/bash
# prep1367.sh: CPU only, no device. Task #1367's data folder /home/smarton/fasth3/data/t1367, from copies:
# of task 1357's folder (read only for this task; itself copies of task 1315's), so the clips come from the same tree,
# pictures and kernels as task 1357's served and g31 clips:
#   tree-f08d45a1ebf1  its source tree of ltx-rt f08d45a1ebf1 (git archive of models, tests, conftest), a reflink copy
#   dit_cache          its weight cache, a reflink copy; the old Eros (q7a) leaf is a link to serving's own cache leaf
#                      under /home/sulphur/tt_dit_cache (read only: the driver loads the transformer with
#                      create_cache=False and fails on a miss, so nothing is written)
#   jit                its kernel cache, a reflink copy
#   frames, cases.json its fitted ex4 pictures (1344x768, cover crop) and its cases file
# btrfs: a reflink copy takes no room until a file changes.
set -eo pipefail
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
R=/home/smarton/fasth3/data/t1367; Q=/home/smarton/fasth3/data/t1357; F=$Q
S7=/home/sulphur/tt_dit_cache/minimax-h3-q7/minimax-h3
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
  [ ! -e $T.new ] || { echo "T1367_PREP $T.new is left from a stopped run: look at it, then remove it" >&2; exit 4; }
  cp -a --reflink=auto $Q/tree-${SHA:0:12} $T.new
  mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "T1367_PREP $T is not $SHA" >&2; exit 3; }
if [ ! -d $R/dit_cache ]; then
  [ ! -e $R/dit_cache.new ] || { echo "T1367_PREP $R/dit_cache.new is left from a stopped run" >&2; exit 4; }
  cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete
  mv $R/dit_cache.new $R/dit_cache
fi
L=$R/dit_cache/minimax-h3/comfy_pruned_q7a_40265608072_resident_adaln
if [ ! -e $L/TP4_0_SP8_1_mesh4x8_bf16 ]; then
  [ -e $S7/comfy_pruned_q7a_40265608072_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || { echo "T1367_PREP no q7a leaf in serving's cache" >&2; exit 3; }
  mkdir -p $L
  ln -s $S7/comfy_pruned_q7a_40265608072_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16 $L/TP4_0_SP8_1_mesh4x8_bf16
fi
if [ -z "$(ls -A $R/jit)" ]; then
  cp -a --reflink=auto $Q/jit/. $R/jit/
  echo "T1367_PREP jit copied: $(find $R/jit -type f | wc -l) files"
fi
for f in ex4-first.png ex4-last.png; do
  [ -e $R/frames/$f ] || cp --reflink=auto $F/frames/$f $R/frames/$f
  cmp $F/frames/$f $R/frames/$f
done
[ -e $R/cases.json ] || cp $F/cases.json $R/cases.json
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "T1367_PREP broken link under $R/dit_cache" >&2; exit 3; }
echo "T1367_PREP ok: $(ls $R | tr '\n' ' ')"
