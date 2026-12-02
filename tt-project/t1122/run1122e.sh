#!/bin/bash
# run1122e.sh <main commit> <hf.e|lx.e> <budget s, at most 570>|check <plan> [<optional plan>|-]
# Arm e of task #1122: one blx04 broker job on the tt-metal main build of task 1108 (worktrees/t1108-main), one model
# load, the plan's text clips (drive_t1122e.py: tokens <ex1|ex4|c4>-<6|10>-f<forwards>-e-s<seed>), each kept as lossless
# yuv420p frames + waveform in out/<label>/ in drive_t1122.py's record format (export: post1122.py).
# From tt-project/t1108/run1108.sh. No file of main's is edited: the driver is copied in as an extra test file and
# removed again. Nothing large is written: the converted leaves of task 1060 are read through links of this task's
# own, a transformer with no leaf (HyperFlow) is converted in memory. The JIT cache is this task's own (jit-main).
# No ltx-rt switch reaches main: every H3_/MINIMAX_H3_/TT_DIT_/LTX_ variable is unset first.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1122; D=$P/t1122; T=$P/t1108
W=$P/worktrees/t1108-main; C60=/home/smarton/fasth3/data/t1060/dit_cache/minimax-h3
die() { echo "T1122_INPUT $*"; exit 3; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1122_INPUT budget $BUDGET over 570"; exit 2; }
case $LABEL in hf.e|lx.e) ;; *) echo "T1122_INPUT unknown label $LABEL"; exit 2 ;; esac
[ "$(cat $T/build1108.done 2>/dev/null)" = 0 ] || die "the build of $W is not done clean"
[ "$(cat $T/COMMIT.build 2>/dev/null)" = "$SHA" ] || die "the build is of $(cat $T/COMMIT.build 2>/dev/null), not $SHA"
[ "$(git -C $W rev-parse HEAD)" = "$SHA" ] || die "$W is not at $SHA"
[ -z "$(git -C $W status --porcelain --untracked-files=no -- models ttnn tt_metal)" ] || die "$W has edits under models, ttnn or tt_metal"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit-main
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache-main
M=/home/smarton/models/minimax-h3; A=/home/smarton/models/lightx2v-h3-turbo
NEED="$W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $D/drive_t1122e.py $R/cases.json
  $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer
  $C60/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json"
case $LABEL in
  hf.e) NEED="$NEED $A/minimax_h3_hyperflow_8step_v1.0.safetensors" ;;
  lx.e) NEED="$NEED $A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors" ;;
esac
for f in $NEED; do [ -e "$f" ] || die "missing $f"; done
mkdir -p $R/tmp $R/jit-main $R/dit_cache-main/minimax-h3 || die "cannot write under $R"
# task 1060's converted leaves (main's pipeline code), read through links
for leaf in $C60/*; do
  [ -d "$leaf" ] || continue
  [ -e "$R/dit_cache-main/minimax-h3/$(basename $leaf)" ] || ln -s "$leaf" "$R/dit_cache-main/minimax-h3/$(basename $leaf)" || die "cannot link $leaf"
done
O=$R/out/$LABEL
export T1122_ROOT=$O T1122_LABEL=$LABEL T1122_SHA=$SHA T1122_PLAN=$PLAN T1122_OPT=$OPT
DRIVER=$D/drive_t1122e.py
if [ "$BUDGET" = check ]; then echo "T1122 check ok: $LABEL on tt-metal main $SHA (worktrees/t1108-main), plan $PLAN, optional ${OPT:-none}"; exit 0; fi
if [ "${T1122_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1122e_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1122_ROOT=$R/tmp/collect T1122_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1122e) || rc=$?
  rm -f $DRV; exit $rc
fi
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1122_DEADLINE=$((START + BUDGET - 40)) T1122_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1122_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" \
  switches "$(env | grep -E '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1122e_job.py
cp $DRIVER $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1122e 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1122 $LABEL: ok"; exit 0; fi
  echo "T1122 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
fi
# pytest's own timeout cutting the one test is out of time too (task 1108, job 007: cut while kernels compiled; what a
# job compiles stays in the JIT cache, so the next job goes on from there)
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log && cut=1
if [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1122 $LABEL: stopped by the clock or a signal (rc $prc, cut by pytest's timeout $cut): resumable"; exit 7
fi
echo "T1122_PYTEST_FAIL $LABEL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1122_INPUT' run.last.log | head -1 | cut -c1-300)"; exit 6
