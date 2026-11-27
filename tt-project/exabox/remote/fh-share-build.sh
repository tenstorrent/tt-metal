#!/bin/bash
# fh-share-build.sh <tree> (exabox login node; no device, no Slurm job, no compile): one build per build key.
# A tree that needs a build takes the build of another tree whose build key (fh_build_key: every tracked file
# but Python, docs, models/ and tt-project/) is the same and that is built, by copy. So a task's own tree at a
# head that only differs in Python from a built tree needs no build job and holds no device node for it.
# Copied: what a run reads (build_Release/lib, the tools' executables, runtime/, the generated HAL headers, the
# precompiled firmware, ttnn/ttnn/_ttnn.so), not the object files. The copy is marked
# (build_Release/.fh-shared); a later real build of the tree (fh-job.sbatch) removes it first.
# Called by fh-run.sh for a run submitted with --share-build. exit 0 = the tree counts as built (.built
# written); 1 = no donor or not applicable: the run submits a build job as before.
set -o pipefail
. "$(dirname "$(readlink -f "$0")")/fh-lib.sh"
t=${1:?tree}; W=$F/trees/$t
key() { sed -n 's/^build_key=//p' "$1" 2>/dev/null; }
say() { echo "[fh-share-build $(date -u +%T)] $*"; }
k=$(key $F/trees/.$t.want); [ -n "$k" ] && [ -e $W/.git ] || { say "$t: no synced tree"; exit 1; }
exec 8> $F/trees/.$t.share.lock; flock -w 900 8 || { say "$t: another copy holds the tree"; exit 1; }
[ "$(key $F/trees/.$t.built)" != "$k" ] || { say "$t is built for ${k:0:12}"; exit 0; }
if [ -e $W/build_Release/CMakeCache.txt ] && [ ! -e $W/build_Release/.fh-shared ]; then say "$t has a build of its own for another build key: a build job updates it"; exit 1; fi
if fh_slurm squeue -h -u $USER -o '%i %k' | grep -qE "trees=([^ ]*,)?$t(,|$)"; then say "a job of ours uses tree $t: its build is not changed"; exit 1; fi
[ "$(fh_build_key $W)" = "$k" ] || { say "$t does not match its .want record"; exit 1; }
donor=; BQ=$(fh_slurm squeue -h -u $USER -o '%i %j %k')
for wf in $F/trees/.*.want; do
  d=${wf##*/.}; d=${d%.want}; D=$F/trees/$d
  [ "$d" != "$t" ] && [ "$(key $wf)" = "$k" ] && [ "$(key $F/trees/.$d.built)" = "$k" ] || continue
  ! grep -qE -- "-build trees=([^ ]*,)?$d(,|$)" <<<"$BQ" || continue  # its build job is queued or running
  [ -s $D/ttnn/ttnn/_ttnn.so ] && [ -s $D/build_Release/lib/_ttnncpp.so ] && [ -d $D/runtime/sfpi ] && [ -d $D/tt_metal/llrt/hal/generated ] || continue
  if [ ! -e $D/build_Release/.fh-shared ]; then donor=$d; break; fi  # a real build first; a copied one also serves
  donor=${donor:-$d}
done
[ -n "$donor" ] || { say "no built tree has build key ${k:0:12}: $t needs a build job"; exit 1; }
D=$F/trees/$donor
snap=$(cat $F/trees/.$donor.want $F/trees/.$donor.built 2>/dev/null | md5sum)
S=$W/.fh-share.tmp; rm -rf $S; mkdir -p $S/build_Release/tools $S/tt_metal/llrt/hal $S/ttnn $S/triage || exit 1
t0=$(date +%s)
cp -a $D/build_Release/lib $S/build_Release/lib \
  && cp -a $D/runtime $S/runtime \
  && cp -a $D/tt_metal/llrt/hal/generated $S/tt_metal/llrt/hal/generated \
  && { [ ! -d $D/tt_metal/pre-compiled ] || cp -a $D/tt_metal/pre-compiled $S/tt_metal/pre-compiled; } \
  && cp -p $D/ttnn/ttnn/_ttnn.so $S/ttnn/_ttnn.so || { say "the copy from $donor failed"; rm -rf $S; exit 1; }
find $D/build_Release/tools -maxdepth 1 -type f -perm -u+x -exec cp -p {} $S/build_Release/tools/ \; 2>/dev/null
[ ! -f $D/tools/triage/inspector_capnp.pyi ] || cp -p $D/tools/triage/inspector_capnp.pyi $S/triage/
[ "$(cat $F/trees/.$donor.want $F/trees/.$donor.built 2>/dev/null | md5sum)" = "$snap" ] && cmp -s $D/ttnn/ttnn/_ttnn.so $S/ttnn/_ttnn.so \
  && cmp -s $D/build_Release/lib/_ttnncpp.so $S/build_Release/lib/_ttnncpp.so || { say "donor $donor changed during the copy"; rm -rf $S; exit 1; }
[ "$(key $F/trees/.$t.want)" = "$k" ] || { say "$t changed during the copy"; rm -rf $S; exit 1; }
echo "donor=$donor build_key=$k $(date -u +%FT%TZ)" > $S/build_Release/.fh-shared
rm -rf $W/build_Release $W/build $W/runtime $W/tt_metal/llrt/hal/generated $W/tt_metal/pre-compiled
mv $S/build_Release $W/build_Release && ln -sfn build_Release $W/build && mv $S/runtime $W/runtime \
  && mv $S/tt_metal/llrt/hal/generated $W/tt_metal/llrt/hal/generated \
  && { [ ! -d $S/tt_metal/pre-compiled ] || mv $S/tt_metal/pre-compiled $W/tt_metal/pre-compiled; } \
  && mv -f $S/ttnn/_ttnn.so $W/ttnn/ttnn/_ttnn.so || { say "moving the copy into $t failed: $t needs a build job"; exit 1; }
[ ! -f $S/triage/inspector_capnp.pyi ] || mv -f $S/triage/inspector_capnp.pyi $W/tools/triage/ 2>/dev/null
rm -rf $S
cp $F/trees/.$t.want $F/trees/.$t.built.tmp && mv $F/trees/.$t.built.tmp $F/trees/.$t.built || exit 1
say "$t now runs the build of $donor (build key ${k:0:12}, copied in $(( $(date +%s) - t0 )) s): no build job"
