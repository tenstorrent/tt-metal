#!/bin/bash
# run1431.sh <label> <budget seconds | check> <plan> <optional plan | ->
# One blx04 broker job of task #1431 (obligation o569, the head dip of two-pass start-picture clips; user message id
# 3131): one model load of a low-step file, then the plan's clips of the hedgehog ex4 start picture at 10 s 1344x768
# (drive_t1431.py), kept as lossless yuv420p frames. Rule: /home/smarton/fasth3/private/head-dip/RULE.txt.
# A copy of task #1369's run1369.sh. Tree: the ltx-rt tip 74d30a3909cd, taken from git by prep1431.sh; the build is
# task 1140's worktree t1140-land (its C++ sources match the tree); weights and kernel caches staged by prep1431.sh.
#   labels  v1t, v1tb, v1tc, v1td, v1ts (v1ts on the tree of commit 7c2391aefdba)   the ErosMax file /home/sulphur/models/v1/v1t.safetensors
#           mys, mysb   the Mystic 0.25 file /home/sulphur/models/v1/v1tm025.safetensors
# Load switches, as serving sets them for these modes (sulphur ltx_server/h3.py at github/main d0dc070d2):
# H3_SOL_ATTN=0, MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi,
# MINIMAX_H3_SDPA_MM_FIDELITY=lofi, H3_VAE_TILE_OVERLAP=32, MINIMAX_H3_LOWRES_UPSCALER (task 1104's checked copy,
# read only) and MINIMAX_H3_DYNAMIC_LENGTH=0. Per request the driver sets MINIMAX_H3_SAMPLER,
# MINIMAX_H3_PROMPT_KEYFRAMES=0, the two-pass keys of its two-pass arms and, where serving does, H3_SOL_DENSE_JOB=1.
# Set for every clip alike: LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0
[ "$LABEL" != v1ts ] || SHA=7c2391aefdbadc5c8fdc0aae2983635be1c6ef38  # label v1ts: the task branch's commit with MINIMAX_H3_FIRST_LATENT_HOLD=small (arm 2j)
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1431; D=$P/t1431
[ ! -s "$D/plan-$LABEL.txt" ] || { PLAN=$(sed -n 1p "$D/plan-$LABEL.txt"); OPT=$(sed -n 2p "$D/plan-$LABEL.txt"); }  # a plan set after the submit: a queued job keeps its place
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1431_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1431_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1431_INPUT no tree copy of $SHA at $W"; exit 3; }
grep -q '^FIRST_LATENT_HOLD_ENV = ' $W/models/tt_dit/pipelines/minimax_h3/policy.py ||
  { echo "T1431_INPUT the tree copy at $W has no first-latent hold switch"; exit 3; }
[ "$LABEL" != v1ts ] || grep -q '^def full_size_keyframe_anchors' $W/models/tt_dit/pipelines/minimax_h3/policy.py ||
  { echo "T1431_INPUT the tree copy at $W has no small-pass hold"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1431_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1431_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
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
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
case $LABEL in
v1t | v1tb | v1tc | v1td | v1ts) STEM=v1t; DRIVER=$D/drive_t1431.py; CASES=$R/cases.json ;;
mys | mysb) STEM=v1tm025; DRIVER=$D/drive_t1431.py; CASES=$R/cases.json ;;
*) echo "T1431_INPUT unknown label $LABEL"; exit 2 ;;
esac
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
export H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
export T1431_LOAD_KEYS="H3_SOL_ATTN H3_VAE_TILE_OVERLAP MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER"
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1431_ROOT=$O T1431_LABEL=$LABEL T1431_CASES=$CASES T1431_FRAMES=$R/frames T1431_FRAME=$R/frames/ex4-first.png \
  T1431_END=$R/frames/ex4-last.png T1431_REFPIC=$R/frames/ex4-ref.png \
  T1431_PLAN=$PLAN T1431_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER \
  $T1431_CASES $T1431_FRAMES $T1431_FRAME $T1431_END $DRIVER $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1431_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1431_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1431 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, file $H3_TRANSFORMER_FILE, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"; exit 0; }
if [ "${T1431_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1431_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1431_ROOT=$R/tmp/collect T1431_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1431) || rc=$?
  exit $rc  # the driver copy stays in the data tree; the next run writes over it
fi
grep -q '^# READY1431' $DRIVER 2>/dev/null || { echo "T1431_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
for f in stopped done; do [ ! -e $O/$f ] || mv -f $O/$f $O/$f.old; done
export T1431_COMMIT=$want
export HOME=$O/home T1431_DEADLINE=$((START + BUDGET - 40)) T1431_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1431_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" file "$H3_TRANSFORMER_FILE" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1431_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1431 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
: # the driver copy stays in the data tree; the next job writes over it
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1431 $LABEL: ok"; exit 0; fi
  echo "T1431 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1431 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1431 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1431_PYTEST_FAIL $LABEL rc=$prc"; exit 6
