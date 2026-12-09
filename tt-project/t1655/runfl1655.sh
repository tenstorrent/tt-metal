#!/bin/bash
# Task #1655: tt-project/t1642/runfl1642.sh for the author's-branch read of the first + last defects at 768x1344 and
# 1536x672 (10 s seed 49; 15 s seeds 42 and 43; driver drive_flash1655.py, the pictures fitted by task 1622).
# The author's clip, one blx04 broker job: one model load, HyperFlow Flash as its author's branch runs it
# (pshah/hyperflow-flash at <commit>), the clips named by the plan. Changed against runfl1642.sh: the plan check,
# the driver's name, clips and tmp under $R3, and our switches are unset by name prefix with no listing of the environment.
#   runfl1655.sh <commit> <flasha...> <budget seconds <= 570 | check> <plan: ex4s-z768x1344-n243-f6-e-s49,ex4s-z768x1344-n362-f6-e-s42,...> [more clips | -]
# The branch differs from its merge base with main only in python files under models/tt_dit, so task #1445's tree copy
# $R/tree-<commit 12> (read only) runs on the built tt-metal main 87a83b29395d that stage1642.sh put at
# $R2/main-87a83b29395d, at the branch's own defaults: no switch of ours reaches it. No file of the
# built tree is edited; the driver is copied into the tree copy as an extra test file and removed again.
# Kernels: $R2/jit-a (stage1642.sh's copy of task #1445's). #1108's converted leaves (text encoder, VAEs) and task
# #1445's converted Flash transformer leaf are read through links in $R2/dit_cache-a. Clips: $R3/out/<label>/.
# Weights: MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash (task #1444's folder, read only; safetensors only).
# Ends by itself before the 600 s job limit.
# Exit 0 = the clips are there; 7 = out of time, the next job goes on; 3 = an input is missing; else the pytest code.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1445; R2=/home/smarton/fasth3/data/t1642; R3=/home/smarton/fasth3/data/t1655; D=$(cd "$(dirname "$0")" && pwd)
C60=/home/smarton/fasth3/data/t1108/dit_cache/minimax-h3; BBASE=87a83b29395dbb034cbc227508fc5d83e6b2232f
F=/home/smarton/fasth3/data/flash
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:--}; START=$(date +%s)
die() { echo "T1205 main: $*"; echo "T1205_EXIT=3"; exit 3; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
[ "$OPT" = - ] || PLAN="$PLAN,$OPT"
for c in ${PLAN//,/ }; do [[ $c =~ ^w?ex4s-z(1536x672|768x1344)-n(243|362)-f6-e-s(42|43|44|49)$ ]] || die "unknown clip $c"; done
G=/home/smarton/fasth3/tt-metal
case $LABEL in
  flasha*) W=$R/tree-${SHA:0:12}; B=$R2/main-${BBASE:0:12}; TREE=pshahflash; KEY=a
    [ "$(cat $W/COMMIT 2>/dev/null)" = "$(git -C $G rev-parse "$SHA^{commit}" 2>/dev/null)" ] || die "$W is not a copy of $SHA"
    [ -e $R2/stage/DONE-check ] && [ -e $R2/stage/DONE-caches ] || die "stage1642.sh has not ended clean"
    [ "$(cat $R2/stage/COMMIT.build 2>/dev/null)" = $BBASE ] || die "the build of $B is not of $BBASE"
    [ "$(git -C $B rev-parse HEAD)" = $BBASE ] || die "$B is not at $BBASE"
    [ -z "$(git -C $B status --porcelain --untracked-files=no -- ttnn tt_metal)" ] || die "$B has edits under ttnn or tt_metal" ;;
  *) die "unknown label $LABEL" ;;
esac
MODEL=$LABEL
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R3/tmp HF_HUB_OFFLINE=1
JIT=$R2/jit-$KEY; DC=$R2/dit_cache-$KEY; DC45=$R/dit_cache-$KEY/minimax-h3
export TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID LTX_TRACED
# the tree's own defaults: no switch of ours reaches it
for v in ${!H3_@} ${!MINIMAX_H3_@} ${!TT_DIT_@} ${!LTX_EXPORT_@}; do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$DC MINIMAX_H3_FLASH_PATH=$F
M=/home/smarton/models/minimax-h3
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $D/drive_flash1655.py
  $R/cases.json $W/models/tt_dit/tests/models/minimax_h3/common_av.py $W/pytest.ini $W/conftest.py
  $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py $M/text_encoder $M/vae $M/audio_vae $M/tokenizer
  $C60/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json $F/DONE-fl2va $F/fl2va_bf16/config.json $F/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json"
for f in $NEED; do [ -e "$f" ] || die "missing $f"; done
# the pictures fitted to each canvas by task 1622 (tt-project/t1622/fit1622.py), read only
PF=/home/smarton/fasth3/data/t1622/frames
for z in $(echo "$PLAN" | grep -oE 'z[0-9]+x[0-9]+' | sort -u); do for p in first last; do
  [ -e $PF/ex4-$p-$z.png ] || die "missing $PF/ex4-$p-$z.png"
  [ "$(python -c 'import sys; from PIL import Image; print("%dx%d" % Image.open(sys.argv[1]).size)' $PF/ex4-$p-$z.png)" = "${z#z}" ] || die "$PF/ex4-$p-$z.png is not ${z#z}"
done; done
[ -d $JIT/tt-metal-cache ] || die "no kernel cache in $JIT (stage1642.sh)"
ls -d $DC45/transformer_resident_adaln_flash_fl2va_bf16_* > /dev/null 2>&1 || die "no converted Flash transformer in $DC45"
mkdir -p $R3/tmp $R3/out $DC/minimax-h3 || die "cannot write under $R3 or $DC"
# #1108's converted leaves (made by main ef845e9eb28a), read through links
for leaf in $C60/* $DC45/transformer_resident_adaln_flash_fl2va_bf16_*; do
  [ -d "$leaf" ] || continue
  [ -e "$DC/minimax-h3/$(basename $leaf)" ] || ln -s "$leaf" "$DC/minimax-h3/$(basename $leaf)" || die "cannot link $leaf"
done
O=$R3/out/$LABEL
export T1205_FRAME=$PF/ex4-first-z{size}.png T1205_END=$PF/ex4-last-z{size}.png T1205_CASES=$R/cases.json T1205_PLAN=$PLAN
if [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_flash1655_${LABEL}_collect.py
  cp $D/drive_flash1655.py $DRV; rc=0
  (cd $R3/tmp && T1205_ROOT=$R3/tmp/collect-$KEY T1205_LABEL=$MODEL T1205_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  rm -f $DRV; exit $rc
fi
if [ "$BUDGET" = check ]; then echo "T1205 check ok: $TREE $LABEL at ${SHA:0:12} on the build of $(git -C $B rev-parse --short=12 HEAD), clips $PLAN, kernels $(ls $JIT | wc -l) entries"; exit 0; fi
mkdir -p $O/frames || die "cannot write $O"
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home; cd $OUT || die "no $OUT"
END=$((START + BUDGET))
export HOME=$OUT/home T1205_ROOT=$O T1205_LABEL=$MODEL T1205_SHA=$SHA T1205_DEADLINE=$((END - 30))
export T1205_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_flash1655_${LABEL}_job.py
cp $D/drive_flash1655.py $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "T1205 main: $LABEL ($TREE) from ${SHA:0:12}, plan $PLAN, $left s left, job ${T1205_JOB:-none}, $(date '+%F %T %Z')"
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1205 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
ok=0; grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log && [ $prc = 0 ] && ok=1
echo "T1205 main: pytest rc $prc ok $ok clips $(ls $O/*.json 2>/dev/null | grep -c .) done $([ -e $O/done ] && echo yes || echo no) stopped $(cat $O/stopped 2>/dev/null | cut -c1-120)"
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1205_EXIT=0"; exit 0; fi
# pytest's own timeout cutting the one test is out of time too: what a job compiles stays in the kernel cache, so the
# next job goes on from there
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log && cut=1
if [ $ok = 1 ] || [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then echo "T1205_EXIT=7 (pytest rc $prc, cut by its timeout $cut)"; exit 7; fi
echo "T1205_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1205 main:' run.last.log | head -1 | cut -c1-300)"
[ $prc != 0 ] || prc=6
echo "T1205_EXIT=$prc"; exit $prc
