#!/bin/bash
# Task #1419, arms M and P, one blx04 broker job: one model load, the start-picture HyperFlow clips of case ex4 named by
# the plan (drive_main1419.py), from the picture and prompt the ltx-rt clips use.
#   runm1419.sh <commit> <mhf|phf> <budget seconds <= 570 | check> <plan: ex4s-n107-f8-a-s44,...> [more clips | -]
#   mhf = tt-metal main's tip, built in worktrees/t1419-main (t1419/build1419.sh); <commit> is that build's commit.
#   phf = origin/pshah/sol-attn-v3 at <commit> (python files under models/tt_dit only over main ef845e9eb28a): its tree
#         copy $R/tree-<commit 12> on the main build of worktrees/t1205-main (ef845e9eb28a), at its own defaults.
# From tt-project/t1205/runm1205.sh. No file of main's is edited: the driver is copied in as an extra test file and
# removed again. Kernels: $R/jit-main, $R/jit-p (both start empty: no main kernel cache is on this box). #1108's
# converted leaves are read through links; the HyperFlow transformer is converted in memory by the first job of a tree,
# which writes its leaf to $R/dit_cache-<main|p> (jobs 458 and 460 rendered nothing without it); later jobs load it.
# Ends by itself before the 600 s job limit.
# Exit 0 = the clips are there; 7 = out of time, the next job goes on; 3 = an input is missing; else the pytest code.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1419; D=$(cd "$(dirname "$0")" && pwd)
# Slot swap (04:10 PST 12-07): a queued job of this task runs another arm of this task in its place when
# $P/t1419/slot.<label> holds that arm's run script and arguments (used once: the file is renamed). The swapped arm
# never ends with exit 0, so the chain that owns the slot goes on with its own arm in its next job.
if [ -z "$T1419_SLOT" ] && [ "${3:-}" != check ] && [ -z "$T1419_MERGE" ] && [ -s "$P/t1419/slot.${2:-x}" ]; then
  SW=$(head -1 "$P/t1419/slot.$2"); mv "$P/t1419/slot.$2" "$P/t1419/slot.$2.used"
  echo "T1419 slot swap: the job of $2 runs: $SW"; export T1419_SLOT=$2; exec bash $SW
fi
C60=/home/smarton/fasth3/data/t1108/dit_cache/minimax-h3; PBASE=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:--}; START=$(date +%s)
die() { echo "T1205 main: $*"; echo "T1205_EXIT=3"; exit 3; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
[ "$OPT" = - ] || PLAN="$PLAN,$OPT"
for c in ${PLAN//,/ }; do case $c in ex4s-n107-f8-a-s4[234]|ex4s-n243-f8-a-s4[234]) ;; *) die "unknown clip $c" ;; esac; done
G=/home/smarton/fasth3/tt-metal
case $LABEL in
  mhf) W=$P/worktrees/t1419-main; B=$W; TREE=main; KEY=main
    [ "$(cat $D/build1419.done 2>/dev/null)" = 0 ] || die "the build of $B is not done clean"
    [ "$(cat $D/COMMIT.build 2>/dev/null)" = "$SHA" ] || die "the build is of $(cat $D/COMMIT.build 2>/dev/null), not $SHA"
    [ "$(git -C $W rev-parse HEAD)" = "$SHA" ] || die "$W is not at $SHA"
    [ -z "$(git -C $W status --porcelain --untracked-files=no -- models ttnn tt_metal)" ] || die "$W has edits under models, ttnn or tt_metal" ;;
  phf|phs) W=$R/tree-${SHA:0:12}; B=$P/worktrees/t1205-main; TREE=pshah; KEY=p; [ $LABEL != phs ] || TREE=pshahsol
    [ "$(cat $W/COMMIT 2>/dev/null)" = "$(git -C $G rev-parse "$SHA^{commit}" 2>/dev/null)" ] || die "$W is not a copy of $SHA"
    [ "$(cat $P/t1205/build1205.done 2>/dev/null)" = 0 ] || die "the build of $B is not done clean"
    [ "$(cat $P/t1205/COMMIT.build 2>/dev/null)" = $PBASE ] || die "the build of $B is not of $PBASE"
    [ "$(git -C $B rev-parse HEAD)" = $PBASE ] || die "$B is not at $PBASE"
    [ -z "$(git -C $B status --porcelain --untracked-files=no -- ttnn tt_metal)" ] || die "$B has edits under ttnn or tt_metal"
    git -C $G diff --quiet $PBASE "$SHA" -- ttnn tt_metal || die "$SHA differs from $PBASE under ttnn or tt_metal: it needs its own build" ;;
  *) die "unknown label $LABEL" ;;
esac
MODEL=hf
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
JIT=$R/jit-$KEY; DC=$R/dit_cache-$KEY
export TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID LTX_TRACED
# the tree's own defaults: no switch of ours reaches it
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$DC
# phs: Parshwa's branch with its Sol attention on, the way the message of commit f537e97173d1 names it (line 3:
# MINIMAX_H3_SOL_ATTN=1); his pipeline then demands the bucketed eager path (MINIMAX_H3_DYNAMIC_LENGTH=0; no trace is
# the 4x8 default). Every other Sol setting stays at the branch's default.
[ $LABEL != phs ] || export MINIMAX_H3_SOL_ATTN=1 MINIMAX_H3_DYNAMIC_LENGTH=0
M=/home/smarton/models/minimax-h3; A=/home/smarton/models/lightx2v-h3-turbo
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $D/drive_main1419.py $R/frames/ex4-first.png $R/cases.json
  $W/models/tt_dit/tests/models/minimax_h3/common_av.py $W/pytest.ini $W/conftest.py
  $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer
  $C60/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json $A/minimax_h3_hyperflow_8step_v1.0.safetensors"
for f in $NEED; do [ -e "$f" ] || die "missing $f"; done
mkdir -p $R/tmp $JIT $R/out $DC/minimax-h3 || die "cannot write under $R"
# #1108's converted leaves (made by main ef845e9eb28a), read through links
for leaf in $C60/*; do
  [ -d "$leaf" ] || continue
  [ -e "$DC/minimax-h3/$(basename $leaf)" ] || ln -s "$leaf" "$DC/minimax-h3/$(basename $leaf)" || die "cannot link $leaf"
done
O=$R/out/$LABEL
export T1205_FRAME=$R/frames/ex4-first.png T1205_END=$R/frames/ex4-last.png T1205_CASES=$R/cases.json T1205_PLAN=$PLAN T1419_TREE=$TREE
export T1205_NOISE_E= T1205_NOISE_A= T1205_XROWS= T1205_NOISE=
export T1419_FOLD=$R/fold-hf  # the adapter folded into the base transformer by the tree's own code, on disk (CPU pre-step)
if [ "${T1419_MERGE:-}" = 1 ]; then  # CPU only: write that fold; no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_main1419_${LABEL}_fold.py
  mkdir -p $T1419_FOLD || die "cannot write $T1419_FOLD"
  cp $D/drive_main1419.py $DRV; rc=0
  (cd $R/tmp && T1205_ROOT=$R/tmp/fold-$KEY T1205_LABEL=$MODEL T1205_SHA=$SHA T1205_DEADLINE=0 python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=0 "$DRV" -k test_t1419_fold) || rc=$?
  rm -f $DRV; exit $rc
fi
if [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_main1419_${LABEL}_collect.py
  cp $D/drive_main1419.py $DRV; rc=0
  (cd $R/tmp && T1205_ROOT=$R/tmp/collect-$KEY T1205_LABEL=$MODEL T1205_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  rm -f $DRV; exit $rc
fi
if [ "$BUDGET" = check ]; then echo "T1205 check ok: $TREE $LABEL at ${SHA:0:12} on the build of $(git -C $B rev-parse --short=12 HEAD), clips $PLAN, kernels $(ls $JIT | wc -l) entries"; exit 0; fi
mkdir -p $O || die "cannot write $O"
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home; cd $OUT || die "no $OUT"
END=$((START + BUDGET))
export HOME=$OUT/home T1205_ROOT=$O T1205_LABEL=$MODEL T1205_SHA=$SHA T1205_DEADLINE=$((END - 30))
export T1205_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_main1419_${LABEL}_job.py
cp $D/drive_main1419.py $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "T1205 main: $LABEL ($TREE) from ${SHA:0:12}, plan $PLAN, $left s left, job ${T1205_JOB:-none}, $(date '+%F %T %Z')"
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1205 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
ok=0; grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log && [ $prc = 0 ] && ok=1
echo "T1205 main: pytest rc $prc ok $ok clips $(ls $O/*.json 2>/dev/null | grep -c .) done $([ -e $O/done ] && echo yes || echo no) stopped $(cat $O/stopped 2>/dev/null | cut -c1-120)"
if [ $ok = 1 ] && [ -e $O/done ]; then [ -z "$T1419_SLOT" ] || { echo "T1205_EXIT=7 (slot swap from $T1419_SLOT: this plan is kept; the owning chain goes on with its own arm)"; exit 7; }; echo "T1205_EXIT=0"; exit 0; fi
# pytest's own timeout cutting the one test is out of time too: what a job compiles stays in the kernel cache, so the
# next job goes on from there
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log && cut=1
if [ $ok = 1 ] || [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then echo "T1205_EXIT=7 (pytest rc $prc, cut by its timeout $cut)"; exit 7; fi
echo "T1205_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1205 main:' run.last.log | head -1 | cut -c1-300)"
[ $prc != 0 ] || prc=6
echo "T1205_EXIT=$prc"; exit $prc
