#!/bin/bash
# run1140.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1140: one model load, then the plan's clips (drive_t1140.py: tokens
# <alley|c4|ex4s>-<6|10>-f<forwards>-<arm>-s<seed>), each kept as lossless yuv420p frames + waveform (export: post1140.py).
#   label   weights (a label is <model>[.<variant>]; the variant names load-time settings, its clips go to out/<label>)
#   s3      SulphurAI's Sulphur 3 as published: /home/smarton/models/sulphur-3/s3.safetensors through the tree's
#           single-file loader (H3_TRANSFORMER_FILE, layout comfy_pruned); text encoder and VAEs are base H3's
#   s3h     Sulphur 3 re-laid as a regular H3 folder (/home/smarton/models/sulphur-3/h3-layout: base H3's time embedder
#           and AdaLN projections, every other tensor Sulphur 3's; build: hybrid1140.py)
#   s3lx, s3hf  the LightX2V 4-forward and the HyperFlow 8-forward adapter merged over the s3h folder
#   h3      base H3 (the plain transformer; its converted leaf is a read-only link)
#   variant d: our speed defaults disabled at load: MINIMAX_H3_AGMM_MODE=accurate, QKV / FF-up / SDPA matmuls hifi4
#           (main's matmul fidelity), step cache off, AdaLN precompute off, VAE decoder matmuls HiFi4. Its clips run
#           arm d, which adds H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0 on the request.
# No Sol, low-res, step-cache, fidelity or prompt-reuse switch is set at load but the ones the variant names
# (T1140_LOAD_KEYS tells the driver which request switches the load holds). Set here for every arm alike:
# MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
# A leaf of our own (s3, s3h, s3lx, s3hf) that is not converted yet is converted and written by the job that misses
# it (the tree's own load path); that job then stops by its clock (exit 7) and the next one renders.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1140; D=$P/t1140
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
# A tree copy with a BUILD.wt file runs on the build worktree that file names (its build commit: COMMIT.build beside
# this script; the ltx-rt tip after the weekly main merge 0a817e50a13a), with a kernel cache of its own (jit-tip).
JIT=$R/jit
if [ -s $W/BUILD.wt ]; then B=$(cat $W/BUILD.wt); BUILD=$(cat $D/COMMIT.build 2>/dev/null); JIT=$R/jit-tip
  [ -n "$BUILD" ] && [ -d "$B" ] || { echo "T1140_INPUT no recorded build for $B"; exit 3; }; fi
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1140_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1140_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1140_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1140_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
S3=/home/smarton/models/sulphur-3/s3.safetensors; S3H=/home/smarton/models/sulphur-3/h3-layout
A=/home/smarton/models/lightx2v-h3-turbo; export T1140_ADAPTER=
MODEL=${LABEL%%.*}; VARIANT=; [ "$MODEL" = "$LABEL" ] || VARIANT=${LABEL#*.}
export T1140_LOAD_KEYS=
OWN=  # 1: a leaf of our own, converted and written by the first job that misses it; else a read-only link that must exist
case $MODEL in
s3) export H3_TRANSFORMER_FILE=$S3 H3_TRANSFORMER_LAYOUT=comfy_pruned
  LEAF=comfy_pruned_s3_$(stat -Lc %s $S3 2>/dev/null)_resident_adaln; OWN=1 ;;
s3h) export MINIMAX_H3_MODEL_PATH=$S3H TT_DIT_CACHE_DIR=$R/dit_cache-s3h; LEAF=transformer_resident_adaln; OWN=1 ;;
s3hf) export MINIMAX_H3_MODEL_PATH=$S3H TT_DIT_CACHE_DIR=$R/dit_cache-s3h T1140_ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0; OWN=1 ;;
s3lx) export MINIMAX_H3_MODEL_PATH=$S3H TT_DIT_CACHE_DIR=$R/dit_cache-s3h T1140_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0; OWN=1 ;;
h3) export TT_DIT_CACHE_DIR=$R/dit_cache-h3; LEAF=transformer_resident_adaln ;;
*) echo "T1140_INPUT unknown label $LABEL"; exit 2 ;;
esac
export T1140_OWN_LEAF=$OWN
case $VARIANT in
'') ;;
d) export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 \
    MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_DECODER_MM_FIDELITY=HiFi4
  T1140_LOAD_KEYS="MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_STEP_CACHE MINIMAX_H3_ADALN_PRECOMPUTE" ;;
*) echo "T1140_INPUT unknown variant $VARIANT of $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAFDIR=$E/$LEAF; LEAF=$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
NEED=$LEAF; [ -z "$OWN" ] || NEED=
O=$R/out/$LABEL
export T1140_ROOT=$O T1140_LABEL=$LABEL T1140_CASES=$R/cases.json T1140_FRAME=$R/frames/ex4-first.png T1140_PLAN=$PLAN T1140_OPT=$OPT
for f in $H3_TRANSFORMER_FILE $T1140_ADAPTER $NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1140_CASES $T1140_FRAME $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1140_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1140_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1140 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1140_ADAPTER:-none}, file ${H3_TRANSFORMER_FILE:-none}, model folder $MINIMAX_H3_MODEL_PATH, transformer leaf $([ -e $LEAF ] && echo converted || echo 'not converted yet: this job converts and writes it'), load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1140.py
if [ "${T1140_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1140_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1140_ROOT=$R/tmp/collect T1140_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1140) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1140' $DRIVER 2>/dev/null || { echo "T1140_INPUT the driver $DRIVER is not ready"; exit 3; }
# a killed build of ours leaves only its hidden staging folder, inside our own leaf folder: removed before the next build
[ -z "$OWN" ] || [ -e $LEAF ] || for s in $LEAFDIR/.*.staging-*; do [ ! -d "$s" ] || rm -rf "$s"; done
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1140_COMMIT=$want
export HOME=$O/home T1140_DEADLINE=$((START + BUDGET - 40)) T1140_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1140_JOB" cache "$TT_DIT_CACHE_DIR" model_path "$MINIMAX_H3_MODEL_PATH" file "${H3_TRANSFORMER_FILE:-}" leaf "$([ -e $LEAF ] && echo converted || echo missing)" plan "$PLAN" opt "$OPT" adapter "$T1140_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1140_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1140 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1140 $LABEL: ok"; exit 0; fi
  echo "T1140 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1140 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1140_PYTEST_FAIL $LABEL rc=$prc"; exit 6
