#!/bin/bash
# run1115.sh <label> [<budget s, at most 570>|check] [<plan>] [<optional plan>]
# One blx04 broker job of task #1115: one ref2va model load, then the plan's clips (6 s = 158 frames, 1344x768,
# sound), each kept as lossless yuv420p frames + waveform (the crf 17 export and the strip: post1115.py, on the CPU).
# The tree is the commit named in COMMIT.run beside this script, read when the job starts, so a job can wait in the
# broker's queue while the change is finished (tree-<sha12>/ under the data folder: prep1115.sh).
#   label   model, set up as sulphur's reference worker of that model (chat-int ltx_server/h3.py)
#   m       Mystic: H3_TRANSFORMER_FILE=v1tm025.safetensors, comfy_pruned, MiniMaxH3Pipeline task ref2va, Sol as the
#           worker sets it (H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3, MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160)
#   t       10Eros-Max Turbo: v1t.safetensors, comfy_pruned, no Sol setting (h3.SOL_MODES holds the Mystic modes only)
#   lx      LightX2V (serving's h3-fast-r2v): MiniMaxH3TurboPipeline with the ref2v 4-step adapter at strength 1.0,
#           shifts 12/3, no Sol setting. Its converted weights: links to the files of the serving cache's leaf
#           (prep1115.sh lx), never the serving directory itself.
# plan: comma list of <case>-f<forwards>-<kind>-s<seed>[-d] (drive_t1115.py); default: the lines PLAN= and OPT= of
# <label>.plan beside this script, read when the job starts.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1115; D=$P/t1115
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
SHA=$(head -1 $D/COMMIT.run 2>/dev/null); [ ${#SHA} = 40 ] || { echo "T1115_INPUT no commit in $D/COMMIT.run"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1115_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1115_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1115_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1115_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_TRANSFORMER_LAYOUT=comfy_pruned TT_DIT_CACHE_DIR=$R/dit_cache
E=$TT_DIT_CACHE_DIR/minimax-h3
case $LABEL in
m) # sulphur's Mystic worker (h3.py SOL_ENV)
   export H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160
   export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1tm025.safetensors; STEM=v1tm025 ;;
t) export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors; STEM=v1t ;;
lx) unset H3_TRANSFORMER_LAYOUT
   export MINIMAX_H3_LORA_PATH=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors \
     MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0
   MODEL=$MINIMAX_H3_LORA_PATH
   LEAF=$E/transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ;;
*) echo "T1115_INPUT unknown label $LABEL"; exit 2 ;;
esac
if [ $LABEL != lx ]; then
  MODEL=$H3_TRANSFORMER_FILE
  LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
fi
PLAN=$(sed -n 's/^PLAN=//p' $D/$LABEL.plan 2>/dev/null | head -1); OPT=$(sed -n 's/^OPT=//p' $D/$LABEL.plan 2>/dev/null | head -1)
PLAN=${3:-$PLAN}; [ $# -ge 4 ] && OPT=$4
[ -n "$PLAN" ] || { echo "T1115_INPUT no plan (argument or $D/$LABEL.plan)"; exit 2; }
O=$R/out/$LABEL
export T1115_ROOT=$O T1115_LABEL=$LABEL T1115_CASES=$R/fixtures/cases.json T1115_FRAMES=$R/frames T1115_PLAN=$PLAN T1115_OPT=$OPT \
  T1115_PROMPTS=$D T1115_SHA=$SHA
for f in $MODEL $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer_ref \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1115_CASES $D/promptB1.txt $D/promptB2.txt $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1115_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1115_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1115 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}"; exit 0; }
DRIVER=$D/drive_t1115.py
if [ "${T1115_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1115_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1115_ROOT=$R/tmp/collect T1115_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1115) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1115' $DRIVER 2>/dev/null || { echo "T1115_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp $R/frames; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1115_DEADLINE=$((START + BUDGET - 40)) T1115_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1115_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1115_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1115 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1115 $LABEL: ok"; exit 0; fi
  echo "T1115 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1115 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1115_PYTEST_FAIL $LABEL rc=$prc"; exit 6
