#!/bin/bash
# run1485.sh <label> <budget seconds | check> <plan> <optional plan | ->
# One blx04 broker job of task #1485 (obligation o569, the head dip of the served two-pass recipe with the LCM step
# noise redrawn and the start noise kept; user message id 3131): one model load of the ErosMax low-step file, then the plan's clips of the
# hedgehog ex4 start picture at 10 s 1344x768 (drive_t1485.py), kept as lossless yuv420p frames. Rule (Addendum 15):
# /home/smarton/fasth3/private/head-dip/RULE.txt.
# A copy of task #1462's run1462.sh (itself task #1431's run1431.sh) with the names changed. Tree: the task branch's commit 1159a1ab1349 (MINIMAX_H3_FIRST_LATENT_HOLD=small:<N>
# on the ltx-rt tip 9ef37adb150f), taken from git by prep1485.sh into this task's data folder; the build is task 1442's
# worktree t1442-build of 74d30a3909cd (its C++ sources match the tree); weights, kernel caches, cases and frames are
# task 1431's, read in place under /home/smarton/fasth3/data/t1431 (this task's own ledger record).
#   label  v1tp   the ErosMax file /home/sulphur/models/v1/v1t.safetensors; arms 2p (S) and 2x (K: S with the keyframe latents as the VAE posterior's mean)
# Load switches, as serving sets them for these modes (sulphur ltx_server/h3.py at github/main d0dc070d2):
# H3_SOL_ATTN=0, MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi,
# MINIMAX_H3_SDPA_MM_FIDELITY=lofi, H3_VAE_TILE_OVERLAP=32, MINIMAX_H3_LOWRES_UPSCALER (task 1104's checked copy,
# read only) and MINIMAX_H3_DYNAMIC_LENGTH=0. Per request the driver sets MINIMAX_H3_SAMPLER,
# MINIMAX_H3_PROMPT_KEYFRAMES=0, the two-pass keys of its two-pass arms and, where serving does, H3_SOL_DENSE_JOB=1.
# Set for every clip alike: LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=1159a1ab1349dba44994199beebe40c31ad60ac0  # the task branch's commit with MINIMAX_H3_FIRST_LATENT_HOLD=small:<N> (arms 2u, 2v)
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1480; C=/home/smarton/fasth3/data/t1431; D=$P/t1485
[ ! -s "$D/plan-$LABEL.txt" ] || { PLAN=$(sed -n 1p "$D/plan-$LABEL.txt"); OPT=$(sed -n 2p "$D/plan-$LABEL.txt"); }  # a plan set after the submit: a queued job keeps its place
B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null); JIT=$C/jit  # task 1442's build: t1140-land was swept at 13:23 PST 12-07
[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] && [ -n "$BUILD" ] || { echo "T1485_INPUT task 1442's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1485_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1485_INPUT no tree copy of $SHA at $W"; exit 3; }
grep -q '^FIRST_LATENT_HOLD_ENV = ' $W/models/tt_dit/pipelines/minimax_h3/policy.py ||
  { echo "T1485_INPUT the tree copy at $W has no first-latent hold switch"; exit 3; }
grep -q '^def full_size_keyframe_anchors' $W/models/tt_dit/pipelines/minimax_h3/policy.py &&
  grep -q '^def first_latent_hold' $W/models/tt_dit/pipelines/minimax_h3/policy.py ||
  { echo "T1485_INPUT the tree copy at $W has no small-pass hold with a count"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1485_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1485_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
# The kernel cache in $JIT was built under the swept build path: each kernel's build hash holds the -I paths under the
# root. Task 1442 linked the old path to its build (ledger entry of seqc1442.sh); with the link the cache stays warm.
OLD=$P/worktrees/t1140-land
if [ -L $OLD ] && [ "$(readlink -f $OLD)" = "$B" ]; then export TT_METAL_RUNTIME_ROOT=$OLD; else echo "T1485 note: no link $OLD -> $B: kernels compile cold under the new root"; fi
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_SOL_POOLED \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD MINIMAX_H3_LOWRES_KEYFRAME_CLEAN \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_PROMPT_KEYFRAMES CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$C/dit_cache
case $LABEL in
v1tp) STEM=v1t; DRIVER=$D/drive_t1485.py; CASES=$C/cases.json ;;
*) echo "T1485_INPUT unknown label $LABEL"; exit 2 ;;
esac
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
export H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
export T1485_LOAD_KEYS="H3_SOL_ATTN H3_VAE_TILE_OVERLAP MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER"
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1485_ROOT=$O T1485_LABEL=$LABEL T1485_CASES=$CASES T1485_FRAMES=$C/frames T1485_FRAME=$C/frames/ex4-first.png \
  T1485_END=$C/frames/ex4-last.png T1485_REFPIC=$C/frames/ex4-ref.png \
  T1485_PLAN=$PLAN T1485_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER \
  $T1485_CASES $T1485_FRAMES $T1485_FRAME $T1485_END $DRIVER $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1485_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1485_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1485 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, file $H3_TRANSFORMER_FILE, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"; exit 0; }
mkdir -p $R/tmp
if [ "${T1485_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1485_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1485_ROOT=$R/tmp/collect T1485_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1485 | tee $R/tmp/collect.out; exit ${PIPESTATUS[0]}) || rc=$?
  # job 985 died in 15 s on a 1x32 mesh: the mesh parameters had slid off the test onto a helper
  [ $rc != 0 ] || grep -q 'test_t1485\[[^]]*4x8\]' $R/tmp/collect.out || { echo "T1485_INPUT the collected test carries no 4x8 mesh"; rc=3; }
  exit $rc  # the driver copy stays in the data tree; the next run writes over it
fi
if [ "${T1485_COLLECT:-}" = 2 ]; then  # CPU only: the plan's tokens and the step-noise redraw (Addendum 15), no pytest, no device
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1485_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1485_ROOT=$R/tmp/collect T1485_DEADLINE=0 python -c "
import importlib.util, sys
spec = importlib.util.spec_from_file_location('drive_t1485_plan', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); mod.plan_check1485()" "$DRV") || rc=$?
  exit $rc
fi
grep -q '^# READY1485' $DRIVER 2>/dev/null || { echo "T1485_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
for f in stopped done; do [ ! -e $O/$f ] || mv -f $O/$f $O/$f.old; done
export T1485_COMMIT=$want
export HOME=$O/home T1485_DEADLINE=$((START + BUDGET - 40)) T1485_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1485_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" file "$H3_TRANSFORMER_FILE" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1485_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1485 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
: # the driver copy stays in the data tree; the next job writes over it
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1485 $LABEL: ok"; exit 0; fi
  echo "T1485 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1485 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1485 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1485_PYTEST_FAIL $LABEL rc=$prc"; exit 6
