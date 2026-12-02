#!/bin/bash
# run1166.sh <label> <budget s, at most 570>|check <plan>
# The blx04 broker job of task #1166: one model load on the ltx-rt head named in COMMIT.run beside this script, with
# no switch set, then the plan's clip: the device twin of the ComfyUI reference of ErosMax full (ref1166.py), 22
# frames at 448x256 from the reference's start noise. Tree copy, kernel cache and converted-weight links: prep1166.sh.
# label: v1n.r = ErosMax full (/home/sulphur/models/v1/v1n.safetensors, comfy_pruned), h3.r = base H3 full (no file).
# plan: comma list of ex4r-r-f<forwards>-t-s<seed> (drive_t1166.py).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:?budget}; PLAN=${3:-}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1166; D=$P/t1166
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build)  # the build past the weekly main merge
SHA=$(head -1 $D/COMMIT.run 2>/dev/null); [ ${#SHA} = 40 ] || { echo "T1166_INPUT no commit in $D/COMMIT.run"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1166_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1166_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1166_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1166_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_POOLED H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE
# The run scripts' standing settings (tasks 1125, 1143, 1165): where the weights and caches are, a fixed clip length,
# traced forwards, no decode warm-up at the load. None of them is one of the four speed defaults or a request switch.
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
RAW=/home/sulphur/models/v1/v1n.safetensors
case $LABEL in
v1n.r) export H3_TRANSFORMER_FILE=$RAW H3_TRANSFORMER_LAYOUT=comfy_pruned
  LEAF=comfy_pruned_v1n_$(stat -Lc %s $RAW 2>/dev/null)_resident_adaln ;;
h3.r) LEAF=transformer_resident_adaln ;;
*) echo "T1166_INPUT unknown label $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
[ -n "$PLAN" ] || { echo "T1166_INPUT no plan"; exit 2; }
O=$R/out/$LABEL
export T1166_ROOT=$O T1166_LABEL=$LABEL T1166_CASES=$R/cases.json T1166_FRAME448=$R/frames/ex4-first-448x256.png \
  T1166_REF=$R/ref T1166_PLAN=$PLAN T1166_SHA=$SHA
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1166_CASES $T1166_FRAME448 $TT_METAL_CACHE \
  $T1166_REF/ex4-s44-f22/noise-video.npy $T1166_REF/ex4-s44-f22/noise-audio.npy $T1166_REF/ex4-s44-f22/sigmas.npy; do
  [ -e "$f" ] || { echo "T1166_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1166_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SWITCHES=$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|REFINE|MM_|VIDEO_SHIFT|AUDIO_SHIFT)|H3_VAE_DECODER|H3_STEPS)' | sort | tr '\n' ' ')
[ "$BUDGET" != check ] || { echo "T1166 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, file ${H3_TRANSFORMER_FILE:-none}, load switches '${SWITCHES}' (empty: none set)"; exit 0; }
DRIVER=$D/drive_t1166.py
if [ "${T1166_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1166_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1166_ROOT=$R/tmp/collect T1166_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1166) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1166' $DRIVER 2>/dev/null || { echo "T1166_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1166_DEADLINE=$((START + BUDGET - 40)) T1166_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' SHA "$SHA" LABEL "$LABEL" left "$left" job "$T1166_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" \
  file "${H3_TRANSFORMER_FILE:-none}" load_switches "'${SWITCHES}' (empty: none set)"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1166_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1166 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1166: ok"; exit 0; fi
  echo "T1166: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1166: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1166_PYTEST_FAIL rc=$prc"; exit 6
