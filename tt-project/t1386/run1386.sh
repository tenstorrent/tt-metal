#!/bin/bash
# Task #1386: a names-changed copy of tt-project/t1372/run1372.sh: own data root, task 1372 v1nm025 loader folder read in place (the driver sets MINIMAX_H3_PROMPT_REUSE=0 for each clip).
# run1386.sh <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1372 (order o497: an arm that keeps the background of start-picture clips, for Mystic
# and for ErosMax at 4 steps): one model load, then the plan's clips of the hedgehog ex4 picture at 10 s, kept as
# lossless yuv420p frames.
# A copy of task #1361's run1361.sh with the names changed and the adapter labels added: same tree f08d45a1ebf1 (our
# last ltx-rt landing), same build worktree t1140-land, the kernel and weight caches prep1372.sh staged.
#   label   v1t        drive_t1386.py on /home/sulphur/models/v1/v1t.safetensors (ErosMax v1 Turbo)
#   label   v1nm025lx  the H3 folder hybrid1372.sh built from v1nm025 (full ErosMax + Mystic 0.25), LightX2V merged at
#                      load by the Turbo pipeline
#   label   v1nm025hf  the same folder with HyperFlow merged at load. The first job of an adapter label converts and
#                      writes the label's own cached weights (it ends with exit 7); later jobs read them.
# Load switches, as serving sets them for every ErosMax and Mystic mode (sulphur ltx_server/h3.py at 53b0d6c93):
# H3_SOL_ATTN=0, MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi,
# MINIMAX_H3_SDPA_MM_FIDELITY=lofi, and the recipe's one load key MINIMAX_H3_LOWRES_UPSCALER (task 1104's checked
# copy, read only). Per request the driver sets MINIMAX_H3_SAMPLER, the two-pass keys of its two-pass arms and, where
# serving does, H3_SOL_DENSE_JOB=1.
# Set for every clip alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=f08d45a1ebf12d3838515acd790ec42a60e6e1cf
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1386; D=$P/t1386
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1386_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1386_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1386_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1386_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1386_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
A=/home/smarton/models/lightx2v-h3-turbo; DRIVER=$D/drive_t1386.py; CASES=$R/cases.json; OWN=
export T1386_ADAPTER=
case $LABEL in
v1t) STEM=v1t  # part B: the ErosMax v1 Turbo file, as task 1361's run1361.sh loaded it
  export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
  SRCFILE=$H3_TRANSFORMER_FILE
  LEAFNAME=comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln ;;
v1nm025hf) OWN=1  # part A: full ErosMax + Mystic 0.25 as a regular H3 folder (hybrid1123.py), HyperFlow folded in at load
  export MINIMAX_H3_MODEL_PATH=/home/smarton/fasth3/data/t1372/h3-layout/v1nm025 TT_DIT_CACHE_DIR=$R/dit_cache-v1nm025 T1386_ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
  SRCFILE=$MINIMAX_H3_MODEL_PATH/SOURCE.json
  LEAFNAME=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
v1nm025lx) OWN=1  # part A: the same folder with the LightX2V 4-step adapter folded in at load
  export MINIMAX_H3_MODEL_PATH=/home/smarton/fasth3/data/t1372/h3-layout/v1nm025 TT_DIT_CACHE_DIR=$R/dit_cache-v1nm025 T1386_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  SRCFILE=$MINIMAX_H3_MODEL_PATH/SOURCE.json
  LEAFNAME=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
*) echo "T1386_INPUT unknown label $LABEL"; exit 2 ;;
esac
export T1386_OWN_LEAF=$OWN
export H3_SOL_ATTN=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
export T1386_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER"
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAFDIR=$E/$LEAFNAME; LEAF=$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
NEED=$LEAF; [ -z "$OWN" ] || NEED=  # an adapter label writes its own leaf on a miss: not an input
O=$R/out/$LABEL
export T1386_ROOT=$O T1386_LABEL=$LABEL T1386_CASES=$CASES T1386_FRAMES=$R/frames T1386_FRAME=$R/frames/ex4-first.png \
  T1386_END=$R/frames/ex4-last.png T1386_REFPIC=$R/frames/ex4-ref.png \
  T1386_PLAN=$PLAN T1386_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $SRCFILE $T1386_ADAPTER $NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER \
  $T1386_CASES $T1386_FRAMES $T1386_FRAME $T1386_END $DRIVER $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1386_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1386_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1386 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, file ${H3_TRANSFORMER_FILE:-none}, model folder $MINIMAX_H3_MODEL_PATH, adapter ${T1386_ADAPTER:-none}, leaf $([ -e $LEAF ] && echo converted || echo "not converted yet"), load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
if [ "${T1386_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1386_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1386_ROOT=$R/tmp/collect T1386_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1386) || rc=$?
  exit $rc  # the driver copy stays in the data tree; the next run writes over it
fi
# a killed build of ours leaves only its hidden staging folder, inside our own leaf folder: removed before the next build
[ -z "$OWN" ] || [ -e $LEAF ] || for st in $LEAFDIR/.*.staging-*; do [ ! -d "$st" ] || rm -rf "$st"; done
grep -q '^# READY1386' $DRIVER 2>/dev/null || { echo "T1386_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
for f in stopped done; do [ ! -e $O/$f ] || mv -f $O/$f $O/$f.old; done
export T1386_COMMIT=$want
export HOME=$O/home T1386_DEADLINE=$((START + BUDGET - 40)) T1386_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1386_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" file "${H3_TRANSFORMER_FILE:-none}" model "$MINIMAX_H3_MODEL_PATH" adapter "${T1386_ADAPTER:-none}" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1386_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1386 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
: # the driver copy stays in the data tree; the next job writes over it
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1386 $LABEL: ok"; exit 0; fi
  echo "T1386 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1386 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1386 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1386_PYTEST_FAIL $LABEL rc=$prc"; exit 6
