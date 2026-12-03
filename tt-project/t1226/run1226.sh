#!/bin/bash
# run1226.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# A copy of task #1205's run1205.sh for task #1226 (names 1205 -> 1226, own data folder; a plan token ex<N>_... needs
# frames/ex<N>-first.png; the kernel cache is prep1226.sh's copy of task 1205's). Nothing else differs.
# One blx04 broker job of task #1226: one model load, then the plan's start-frame clips (drive_t1226.py: chain tokens
# [ex6_]<arm>-k<clip>, label lxhc), each kept as lossless yuv420p frames, waveform, final latent rows and the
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
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1226; D=$P/t1226
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1226_INPUT task 1140's build is not finished clean"; exit 3; }
# the served commit of f202 (sulphur's note d10d59f21569d3c5) runs on its own build: task 889's worktree, as tasks 1168 and
# 1191 ran it, with a kernel cache of our own copied from task 1168's
if [ "${SHA:0:12}" = 9cf21b09f31b ]; then
  B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build); JIT=$R/jit-s
  [ "$(cat $P/t889/build889.done 2>/dev/null)" = 0 ] || { echo "T1226_INPUT task 889's build is not finished clean"; exit 3; }
fi
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1226_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1226_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1226_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1226_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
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
case $LABEL in
lxh*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1226_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN ;;
lxb*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_MODE=balanced T1226_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN,MINIMAX_H3_AGMM_MODE ;;  # as served, with tt-metal main's all-gather matmul mode
lxq*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi T1226_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN,MINIMAX_H3_QKV_MM_FIDELITY,MINIMAX_H3_AGMM_MODE,MINIMAX_H3_FF_UP_MM_FIDELITY,MINIMAX_H3_SDPA_MM_FIDELITY ;;  # as served, with the four matmul settings serving sets for 10Eros-Max V1 (its BASE_MATMUL_ENV)
lxd*) export T1226_SET= ;;  # the tree's defaults, no switch
*) echo "T1226_INPUT unknown label $LABEL"; exit 2 ;;
esac
A=/home/smarton/models/lightx2v-h3-turbo
case $LABEL in
hf*) export T1226_ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
lx*) export T1226_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
*) echo "T1226_INPUT unknown label $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32 (blx04 job 153 wrote it)
# the served commit's start-frame encoder is the bfloat16 one (float32 came with 07d96d4d2f21)
[ "${SHA:0:12}" != 9cf21b09f31b ] || ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1226_ROOT=$O T1226_LABEL=$LABEL T1226_CASES=$R/cases.json T1226_FRAME=$R/frames/ex4-first.png T1226_END=$R/frames/ex4-last.png T1226_PLAN=$PLAN T1226_OPT=$OPT
for f in $T1226_ADAPTER $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC \
  $T1226_CASES $T1226_FRAME $T1226_END $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1226_INPUT missing $f"; exit 3; }
done
for c in $(printf '%s\n' "$PLAN,$OPT" | tr ',' '\n' | sed -n 's/^\(ex[0-9]\)_.*/\1/p' | sort -u); do
  [ -e $R/frames/$c-first.png ] && grep -q "\"$c\"" $T1226_CASES || { echo "T1226_INPUT no first picture or prompt of case $c"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1226_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1226 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1226_ADAPTER:-none}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1226.py
if [ "${T1226_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1226_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1226_ROOT=$R/tmp/collect T1226_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1226) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1226' $DRIVER 2>/dev/null || { echo "T1226_INPUT the driver $DRIVER is not ready"; exit 3; }
# Kernels: while our own cache is empty, seed it once from task 1200's cache of the same build and the same
# TT_METAL_HOME (a reflink copy; one device job runs at a time, so nobody writes it now).
S=/home/smarton/fasth3/data/t1200/jit-ours
if [ -z "$(find $TT_METAL_CACHE -type f -print -quit)" ] && [ -n "$(find $S -type f -print -quit 2>/dev/null)" ]; then
  cp -a --reflink=auto $S/. $TT_METAL_CACHE/ && echo "T1226 kernels seeded from $S: $(find $TT_METAL_CACHE -type f | wc -l) files"
fi
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1226_COMMIT=$want
export HOME=$O/home T1226_DEADLINE=$((START + BUDGET - 40)) T1226_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1226_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" adapter "$T1226_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1226_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1226 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1226 $LABEL: ok"; exit 0; fi
  echo "T1226 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1226 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1226 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1226_PYTEST_FAIL $LABEL rc=$prc"; exit 6
