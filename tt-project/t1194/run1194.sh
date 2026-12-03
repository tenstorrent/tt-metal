#!/bin/bash
# run1194.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1194: one model load, then the plan's clip (drive_t1194.py: token
# ex4s-n39-f<forwards>-a-s<seed>), kept as lossless yuv420p frames, waveform, final latent rows and the keyframe
# encode's rows. The device twin of the CPU run of the authors' code: 39 frames, 1344x768, hedgehog ex4, seed 44, the
# CPU run's saved start noise (T1194_REF). Task 1160's run1160.sh with the names changed.
#   label   hf, lx: the HyperFlow 8-forward and the LightX2V 4-forward adapter over the plain H3 transformer
# The commit is ltx-rt's tip (b6a77fd244e6); the libraries are task 1140's post-merge build (worktree t1140-land,
# whose ttnn and tt_metal sources equal the tip's: checked below); the kernel cache is our own copy (prep1194.sh).
# Every clip runs the tree's default path: no Sol, low-res, step-cache, fidelity, hold or prompt-reuse switch is set.
# Set for every clip alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# No timing run: the job's seconds are kept in the record only to size the next job.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1194; D=$P/t1194
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build)
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1194_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1194_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1194_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1194_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1194_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit-tip
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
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
  MINIMAX_H3_DRAM_PROBE
unset H3_SOL_ATTN H3_SOL_COUNT_LOWRES H3_SOL_DENSE_JOB H3_SOL_DENSE_LAYERS H3_SOL_DENSE_STEPS H3_SOL_DENSE_STEPS_JOB H3_SOL_POOLED H3_SOL_PRESET H3_SOL_SINKS H3_SOL_TAU H3_STEPS H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_VAE_ASSEMBLE_BESIDE_DECODE H3_VAE_DECODER_MM_FIDELITY H3_VAE_TILE_OVERLAP LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS LTX_EXPORT_PRESET MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_AGMM_MODE MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_DIT_FSDP MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_LOWRES_SCALE MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_REFINE_DENOISE MINIMAX_H3_REFINE_STEPS MINIMAX_H3_SAMPLER MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_STEP_CACHE MINIMAX_H3_VIDEO_SHIFT TT_DIT_CACHE_RECLAIM_SUPERSEDED TT_DIT_CACHE_VERIFY TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES  # the tip's list (run1188.sh)
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
A=/home/smarton/models/lightx2v-h3-turbo
case $LABEL in
hf*) export T1194_ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
lx*) export T1194_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
*) echo "T1194_INPUT unknown label $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32 (blx04 job 153 wrote it)
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1194_ROOT=$O T1194_LABEL=$LABEL T1194_CASES=$R/cases.json T1194_FRAME=$R/frames/ex4-first.png T1194_END= T1194_REF=/home/smarton/fasth3/data/t1185/cpu-lx T1194_PLAN=$PLAN T1194_OPT=$OPT
for f in $T1194_ADAPTER $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC \
  $T1194_CASES $T1194_FRAME $T1194_REF/noise-video.pt $T1194_REF/noise-audio.pt $T1194_REF/noise-condition.pt $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1194_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1194_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1194 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1194_ADAPTER:-none}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1194.py
if [ "${T1194_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1194_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1194_ROOT=$R/tmp/collect T1194_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1194) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1194' $DRIVER 2>/dev/null || { echo "T1194_INPUT the driver $DRIVER is not ready"; exit 3; }
# Kernels: while our own cache is empty, seed it once from task 1151's cache of the same build and the same
# TT_METAL_HOME (a reflink copy; one device job runs at a time, so nobody writes it now).
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1194_COMMIT=$want
export HOME=$O/home T1194_DEADLINE=$((START + BUDGET - 40)) T1194_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1194_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" adapter "$T1194_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1194_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1194 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1194 $LABEL: ok"; exit 0; fi
  echo "T1194 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1194 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1194 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1194_PYTEST_FAIL $LABEL rc=$prc"; exit 6
