#!/bin/bash
# run1261.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1261: one model load, then the plan's clips (drive_t1261.py), each kept as lossless
# yuv420p frames + waveform. A copy of task #1123's run1123s.sh for one label only:
#   v1nm025lx.d  ErosMax full + Mystic 0.25 (re-laid as a regular H3 folder by hybrid1261.sh) with the LightX2V
#           4-forward adapter merged by the tree's own MiniMaxH3TurboPipeline, loaded as row v1nm025lx of task #1123's
#           table was (variant d: MINIMAX_H3_AGMM_MODE=accurate, QKV / FF-up / SDPA matmuls hifi4, step cache off,
#           AdaLN precompute off, VAE decoder matmuls HiFi4), plus MINIMAX_H3_LOWRES_UPSCALER = the learned latent
#           upscaler's file, which only a request with MINIMAX_H3_LOWRES_UPSCALE=learned uses (arms b and c).
# The tree copy, the build, the kernel cache, the cases, the start frame and the five shared leaves are task #1123's
# (read only; the driver's temporary copy in the tree copy's test folder is removed when the job ends). This task's
# own: the model folder, the cache folder with the transformer leaf, out/ and tmp/ under /home/smarton/fasth3/data/t1261.
# Set here for every arm alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
# The transformer leaf is our own: the job that misses it converts and writes it (the tree's own load path), then
# stops by its clock (exit 7) and the next one renders.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1123; T=/home/smarton/fasth3/data/t1261; D=$P/t1261
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1123S_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1123S_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1123S_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1123S_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$T/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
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
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
[ "$(stat -Lc %s $MINIMAX_H3_LOWRES_UPSCALER 2>/dev/null)" = 364309088 ] || { echo "T1123S_INPUT the upscaler file is not the 364309088-byte one"; exit 3; }
HL=$T/h3-layout
A=/home/smarton/models/lightx2v-h3-turbo; export T1123S_ADAPTER=
MODEL=${LABEL%%.*}; VARIANT=; [ "$MODEL" = "$LABEL" ] || VARIANT=${LABEL#*.}
export T1123S_LOAD_KEYS=
OWN=1  # a leaf of our own, converted and written by the first job that misses it
case $MODEL in
v1nm025lx) BASE=${MODEL%lx}
  export MINIMAX_H3_MODEL_PATH=$HL/$BASE TT_DIT_CACHE_DIR=$T/dit_cache-$BASE T1123S_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
*) echo "T1123S_INPUT unknown label $LABEL"; exit 2 ;;
esac
export T1123S_OWN_LEAF=$OWN
case $VARIANT in
d) export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 \
    MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_DECODER_MM_FIDELITY=HiFi4
  T1123S_LOAD_KEYS="MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_STEP_CACHE MINIMAX_H3_ADALN_PRECOMPUTE" ;;
*) echo "T1123S_INPUT unknown variant $VARIANT of $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAFDIR=$E/$LEAF; LEAF=$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
NEED=$LEAF; [ -z "$OWN" ] || NEED=
O=$T/out/$LABEL
export T1123S_ROOT=$O T1123S_LABEL=$LABEL T1123S_CASES=$R/cases-s3.json T1123S_FRAME=$R/frames/ex4-first.png T1123S_PLAN=$PLAN T1123S_OPT=$OPT
for f in $H3_TRANSFORMER_FILE $T1123S_ADAPTER $NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1123S_CASES $T1123S_FRAME $TT_METAL_CACHE $MINIMAX_H3_LOWRES_UPSCALER; do
  [ -e "$f" ] || { echo "T1123S_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1123S_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1123S check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1123S_ADAPTER:-none}, file ${H3_TRANSFORMER_FILE:-none}, model folder $MINIMAX_H3_MODEL_PATH, transformer leaf $([ -e $LEAF ] && echo converted || echo 'not converted yet: this job converts and writes it'), load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1261.py
if [ "${T1123S_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1261_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $T/tmp && T1123S_ROOT=$T/tmp/collect T1123S_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1123s) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1123S' $DRIVER 2>/dev/null || { echo "T1123S_INPUT the driver $DRIVER is not ready"; exit 3; }
# a killed build of ours leaves only its hidden staging folder, inside our own leaf folder: removed before the next build
[ -z "$OWN" ] || [ -e $LEAF ] || for s in $LEAFDIR/.*.staging-*; do [ ! -d "$s" ] || rm -rf "$s"; done
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $T/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1123S_COMMIT=$want
export HOME=$O/home T1123S_DEADLINE=$((START + BUDGET - 40)) T1123S_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1123S_JOB" cache "$TT_DIT_CACHE_DIR" model_path "$MINIMAX_H3_MODEL_PATH" file "${H3_TRANSFORMER_FILE:-}" leaf "$([ -e $LEAF ] && echo converted || echo missing)" plan "$PLAN" opt "$OPT" adapter "$T1123S_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1261_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1123s 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1123S $LABEL: ok"; exit 0; fi
  echo "T1123S $LABEL: the test passed and the job ended by itself, the plan is not all kept ($(cat $O/stopped 2>/dev/null)): the next job goes on"; exit 0
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1123S $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -qE '^E +Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && ! grep -qE '^E +[A-Za-z.]*(Error|Exception)' run.last.log; then
  # the test's own clock (left - 15 s) ended it and pytest closed before `timeout` did (job 351, #1197: exit 6 with the
  # leaf written, where jobs 242, 257, 299 and 320 ended 124 on the same clock): the same resumable end
  echo "T1123S $LABEL: stopped by the test's clock (pytest-timeout, rc $prc): resumable"; exit 7
fi
echo "T1123S_PYTEST_FAIL $LABEL rc=$prc"; exit 6
