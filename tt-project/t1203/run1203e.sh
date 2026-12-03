#!/bin/bash
# run1203.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1203: one model load, then the plan's start-frame clips (drive_t1203.py: tokens
# ex4s-10-f<forwards>-<arm>-s<seed>), each kept as lossless yuv420p frames, waveform, final latent rows and the
# keyframe encode's rows.
#   label   hf, lx: the HyperFlow 8-forward and the LightX2V 4-forward adapter over the plain H3 transformer
# The commit is ltx-rt's landed head (07d96d4d2f21 or later: the VAE encoder is float32 by default); it sits on the
# weekly main merge 0a817e50a13a, so the libraries are task 1140's post-merge build (worktree t1140-land) and the kernel
# cache is our own, empty at first: the first job compiles every kernel and may be cut by the clock (exit 7; what it
# compiled stays, the next job goes on).
# Every clip runs the tree's default path: no Sol, low-res, step-cache, fidelity, hold or prompt-reuse switch is set,
# and H3_VAE_ENCODER_BF16 is unset.
# Set for every clip alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1203; D=$P/t1203
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build)
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1203_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1203_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1203_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1203_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1203_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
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
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
# the arm's switches by label suffix (after lx): h = as served for adapter modes (sulphur ltx_server/h3.py OFF_ENV)
# run1203e.sh: the h3-10eros arm. erd = served h3-10eros (the Q7 file over the DiT, comfy_pruned layout, no adapter; sulphur's
# h3.OFF_ENV has no entry for it, so the tree's defaults); erb = the same, a load-only job that writes the transformer leaf.
Q7=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
case $LABEL in
erd|erb) export H3_TRANSFORMER_FILE=$Q7 H3_TRANSFORMER_LAYOUT=comfy_pruned T1203_SET=H3_TRANSFORMER_FILE,H3_TRANSFORMER_LAYOUT ;;
*) echo "T1203_INPUT unknown label $LABEL"; exit 2 ;;
esac
[ $LABEL != erb ] || export T1203_BUILD=1
T1203_ADAPTER=; LEAF=comfy_pruned_10Eros_Max_h3_8stepTURBO_beta7_fix1_40265608072_resident_adaln
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32 (blx04 job 153 wrote it)
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1203_ROOT=$O T1203_LABEL=$LABEL T1203_CASES=$R/cases.json T1203_FRAME=$R/frames/ex4-first.png T1203_END=$R/frames/ex4-last.png T1203_PLAN=$PLAN T1203_OPT=$OPT
LEAFNEED=$LEAF; [ $LABEL != erb ] || LEAFNEED=
# T1203_PRELEAF=1 (eros1203b.sh): the chain job is queued behind the leaf job before the leaf exists, so the check before
# the submit does not ask for it; the job itself still does (exit 3 in seconds when the leaf job did not write it).
[ "$BUDGET" != check ] || [ -z "$T1203_PRELEAF" ] || LEAFNEED=
for f in $Q7 $Q7.sha256ok $LEAFNEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC \
  $T1203_CASES $T1203_FRAME $T1203_END $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1203_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1203_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1203 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1203_ADAPTER:-none}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1203e.py
if [ "${T1203_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1203_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1203_ROOT=$R/tmp/collect T1203_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1203) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1203' $DRIVER 2>/dev/null || { echo "T1203_INPUT the driver $DRIVER is not ready"; exit 3; }
# Kernels: while our own cache is empty, seed it once from task 1200's cache of the same build and the same
# TT_METAL_HOME (a reflink copy; one device job runs at a time, so nobody writes it now).
S=/home/smarton/fasth3/data/t1200/jit-ours
if [ -z "$(find $TT_METAL_CACHE -type f -print -quit)" ] && [ -n "$(find $S -type f -print -quit 2>/dev/null)" ]; then
  cp -a --reflink=auto $S/. $TT_METAL_CACHE/ && echo "T1203 kernels seeded from $S: $(find $TT_METAL_CACHE -type f | wc -l) files"
fi
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1203_COMMIT=$want
export HOME=$O/home T1203_DEADLINE=$((START + BUDGET - 40)) T1203_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1203_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" adapter "$T1203_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1203_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1203 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ] || { [ $LABEL = erb ] && [ -e $O/leaf-built ]; }; then echo "T1203 $LABEL: ok"; exit 0; fi
  echo "T1203 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1203 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1203 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1203_PYTEST_FAIL $LABEL rc=$prc"; exit 6
