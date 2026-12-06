#!/bin/bash
# prep1388.sh: CPU only, no device. Task #1388's data folder /home/smarton/fasth3/data/t1388:
#   tree-8f7435b42188  this task's head (git archive of models, tests, conftest, pytest.ini from the shared object store)
#   tree-2e9396fa9340  ltx-rt at the branch point, the same way: the base of the ErosMax hash check
#   dit_cache          task 1357's weight cache, a reflink copy; the old Eros (q7a) leaf is a link to serving's own cache
#                      leaf under /home/sulphur/tt_dit_cache (read only: the driver loads the transformer with
#                      create_cache=False and fails on a miss, so nothing is written)
#   jit                task 1357's kernel cache, a reflink copy
#   frames, cases.json task 1357's fitted ex4 pictures (1344x768, cover crop) and its cases file, so the clips come from
#                      the same pictures as its kept served clips
# btrfs: a reflink copy takes no room until a file changes.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1388; Q0=/home/smarton/fasth3/data/t1357/tree-f08d45a1ebf1
R=/home/smarton/fasth3/data/t1388; Q=/home/smarton/fasth3/data/t1357; F=$Q
S7=/home/sulphur/tt_dit_cache/minimax-h3-10eros/minimax-h3
OURS=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
mkdir -p $R/tmp $R/frames $R/out $R/jit
PATHS=$(cd $Q0 && ls -A | grep -vx COMMIT | tr '\n' ' ')  # what task 1357's tree copy holds, by name
for SHA in 8f7435b421881cebe048b541a5cf432f2ea2b7d3 2e9396fa93401a5417cbdcd59b87b8f5cd665f2c; do
  T=$R/tree-${SHA:0:12}
  if [ ! -e $T/COMMIT ]; then
    [ ! -e $T.new ] || { echo "T1388_PREP $T.new is left from a stopped run: look at it, then remove it" >&2; exit 4; }
    mkdir $T.new
    git -C $G archive $SHA $PATHS | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
  fi
  [ "$(cat $T/COMMIT)" = "$SHA" ] || { echo "T1388_PREP $T is not $SHA" >&2; exit 3; }
done
if [ ! -d $R/dit_cache ]; then
  [ ! -e $R/dit_cache.new ] || { echo "T1388_PREP $R/dit_cache.new is left from a stopped run" >&2; exit 4; }
  cp -a --reflink=auto $Q/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete
  mv $R/dit_cache.new $R/dit_cache
fi
L=$R/dit_cache/minimax-h3/comfy_pruned_q7a_40265608072_resident_adaln
# Serving's q7 folder (/home/sulphur/models/q7/q7a.safetensors and its cache leaf) is gone since 12-05 18:02 PST. The
# same weights are the 10eros-max file (equal size 40265608072 and equal safetensors header digest d17bd72c3ed4, the
# `weights` field of task 1357's records): q7a.safetensors here is a link to our verified copy of it, so the file stem
# the tree reads stays q7a, and the cache leaf is serving's leaf of that file (read only).
# 12-06 00:39 PST: serving put its q7 folder back and removed minimax-h3-10eros, so the link of 12-05 broke (chain
# c1388ten's first submit, 01:18 PST). The leaf is taken from whichever of serving's two folders holds it, the q7 one
# first (the leaf task 1357's served records were made with).
if [ ! -e $L/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ]; then
  leaf=
  for c in /home/sulphur/tt_dit_cache/minimax-h3-q7/minimax-h3/comfy_pruned_q7a_40265608072_resident_adaln \
      $S7/comfy_pruned_10Eros_Max_h3_8stepTURBO_beta7_fix1_40265608072_resident_adaln; do
    [ ! -e $c/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || { leaf=$c/TP4_0_SP8_1_mesh4x8_bf16; break; }
  done
  [ -n "$leaf" ] || { echo "T1388_PREP no old Eros leaf in serving's cache" >&2; exit 3; }
  mkdir -p $L; rm -f $L/TP4_0_SP8_1_mesh4x8_bf16
  ln -s $leaf $L/TP4_0_SP8_1_mesh4x8_bf16
  echo "T1388_PREP old Eros leaf -> $leaf"
fi
[ "$(stat -c %s $OURS)" = 40265608072 ] && [ -e $OURS.sha256ok ] || { echo "T1388_PREP $OURS is not the verified old Eros file" >&2; exit 3; }
[ -e $R/q7a.safetensors ] || ln -s $OURS $R/q7a.safetensors
if [ -z "$(ls -A $R/jit)" ]; then
  cp -a --reflink=auto $Q/jit/. $R/jit/
  echo "T1388_PREP jit copied: $(find $R/jit -type f | wc -l) files"
fi
for f in ex4-first.png ex4-last.png; do
  [ -e $R/frames/$f ] || cp --reflink=auto $F/frames/$f $R/frames/$f
  cmp $F/frames/$f $R/frames/$f
done
[ -e $R/cases.json ] || cp $F/cases.json $R/cases.json
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "T1388_PREP broken link under $R/dit_cache" >&2; exit 3; }
echo "T1388_PREP ok: $(ls $R | tr '\n' ' ')"
