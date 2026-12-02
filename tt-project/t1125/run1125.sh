#!/bin/bash
# run1125.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1125: one model load, then the plan's clips (drive_t1125.py: tokens
# <ex1|ex4|ex4i>-10-f<forwards>-<e|l|g|t|k>-s<seed>), each kept as lossless yuv420p frames + waveform (export: post1125.py).
#   label   v1t = the served 10Eros-Max Turbo file, m025 = Mystic 0.25 (/home/sulphur/models/v1/, layout comfy_pruned)
#           <model>.r / <model>.rd = twins of the ComfyUI reference at 448x256 from its start noise (tokens
#           <c4r|ex4r>-r-f<forwards>-<e|l|c>-s<seed>; .rd also sets accurate matmuls, in the driver before the load)
# No Sol, low-res, step-cache, fidelity, sampler or prompt-reuse switch is set at load; an arm sets its own on its
# request only. Set for every arm alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
# Order 2483: a waiting job is re-planned in place. replan.txt holds two lines: "<sha> <label> <plan>" of the waiting
# job, and "<sha> <label> <plan> <optional plan|->" that it runs instead. Used once (then renamed); never by a check.
RP=$(dirname "$0")/replan.txt
if [ "$BUDGET" != check ] && [ -e "$RP" ] && [ "$(sed -n 1p "$RP")" = "$SHA $LABEL $PLAN" ]; then
  read -r SHA LABEL PLAN OPT < <(sed -n 2p "$RP"); [ "$OPT" != - ] || OPT=
  mv "$RP" "$RP.used"; echo "T1125_REPLAN now $SHA $LABEL $PLAN optional=${OPT:-none}"
fi
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1125; D=$P/t1125
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
# a tree copy of a commit past the weekly main merge names its own build in BUILD.wt: line 1 the build worktree,
# line 2 the file that holds the built commit (label <model>.L: the default path on the landing head, no switch set)
if [ -s $W/BUILD.wt ]; then B=$(sed -n 1p $W/BUILD.wt); BUILD=$(cat "$(sed -n 2p $W/BUILD.wt)"); fi
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1125_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1125_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1125_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1125_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
V=/home/sulphur/models/v1; export T1125_ADAPTER=
MODEL=${LABEL%%.*}
case $MODEL in
v1t) FILE=$V/v1t.safetensors ;;
m025) FILE=$V/v1tm025.safetensors ;;
*) echo "T1125_INPUT unknown label $LABEL"; exit 2 ;;
esac
export H3_TRANSFORMER_FILE=$FILE H3_TRANSFORMER_LAYOUT=comfy_pruned
UPS=; UPSPY=
if [ "$LABEL" = "$MODEL" ]; then  # the card's two-pass arm (k): the latent upscaler is loaded with the model, used only by that arm
  UPS=/home/smarton/fasth3/data/t1104/ref/upscaler.safetensors; UPSPY=$W/models/tt_dit/models/vae/minimax_h3/latent_upscaler_minimax_h3.py
  export MINIMAX_H3_LOWRES_UPSCALER=$UPS
fi
LEAF=comfy_pruned_$(basename $FILE .safetensors)_$(stat -Lc %s $FILE 2>/dev/null)_resident_adaln
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1125_ROOT=$O T1125_LABEL=$LABEL T1125_CASES=$R/cases.json T1125_FRAME=$R/frames/ex4-first.png T1125_PLAN=$PLAN T1125_OPT=$OPT \
  T1125_FRAME448=$R/frames/ex4-first-448x256.png T1125_REF=$R/ref
for f in $H3_TRANSFORMER_FILE $T1125_ADAPTER $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1125_CASES $T1125_FRAME $T1125_FRAME448 $T1125_REF $TT_METAL_CACHE $UPS $UPSPY; do
  [ -e "$f" ] || { echo "T1125_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1125_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1125 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1125_ADAPTER:-none}, file ${H3_TRANSFORMER_FILE:-none}"; exit 0; }
DRIVER=$D/drive_t1125.py
if [ "${T1125_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1125_${LABEL/./}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1125_ROOT=$R/tmp/collect T1125_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1125) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1125' $DRIVER 2>/dev/null || { echo "T1125_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1125_DEADLINE=$((START + BUDGET - 40)) T1125_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1125_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" adapter "$T1125_ADAPTER"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1125_${LABEL/./}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1125 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1125 $LABEL: ok"; exit 0; fi
  echo "T1125 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1125 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1125_PYTEST_FAIL $LABEL rc=$prc"; exit 6
