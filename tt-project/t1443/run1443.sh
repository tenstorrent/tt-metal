#!/bin/bash
# run1443.sh <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1443 (order o569, message ids 3552 and 3556: old Eros with the card's two-pass recipe
# on the device, label P). This script is task 1424's run1424.sh with the names changed and label P added: one model
# load of old Eros (file q7a = 10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors) as serving loads it (comfy_pruned,
# MINIMAX_H3_DYNAMIC_LENGTH=0, H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0), then the plan's start-picture clips of case
# ex4 at 1344x768 (drive_t1443.py, a copy of task #1388's driver). Sources: a copy of ltx-rt 74d30a3909cd under
# /home/smarton/fasth3/data/t1443, run on task #1140's build (checked below to match in ttnn and tt_metal).
# Labels (the load switches; everything else is the tree's default):
#   S     as served
#   P     S plus MINIMAX_H3_LOWRES_UPSCALER (the learned latent upscaler of the two-pass recipe) at load
#   O     every matmul speed default of ours off: MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_QKV_MM_FIDELITY=hifi4
#         MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_AGMM_MODE=accurate H3_VAE_DECODER_MM_FIDELITY=HiFi4
#   sdpa, qkv, ffup, agmm, vaed   S with that one default off
#   sdpa2 S with the SDPA matmul at HiFi2 (MINIMAX_H3_SDPA_MM_FIDELITY=hifi2)
#   R     serving's reference-picture job (file q7r, task ref2va); R-off: R with O's five switches (arm RO)
# The cached weights (norm weights folded, AdaLN tables precomputed) are the served ones in every label: a label
# that would need other weights fails at the driver's cache check instead of building them.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0  # origin/ltx-rt at 22:30 PST 12-06
KIND=${LABEL%%-*}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1443; D=$P/t1443
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1443_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1443_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1443_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1443_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1443_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_PROMPT_KEYFRAMES
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_SOL_ATTN=0
STEM=q7a; export H3_TRANSFORMER_FILE=$R/q7a.safetensors MINIMAX_H3_LOWRES_STEPS=0
EXTRA= MODEL_SUB=transformer; unset H3_TASK H3_WARMUP H3_BUCKET_STEP H3_KEEP_VISION_TOWER H3_EROS_R2V
case $KIND in
  R) # serving's reference-picture job (h3-10eros-r2v at ltx-server 6cee3ec2499d): its own file q7r on the ref2va
     # build, every speed default as the tree has it; serving's picture step and prompt form come from $SERVER
     STEM=q7r; SERVER=$R/ltx-server-6cee3ec2499d; MODEL_SUB=transformer_ref
     export H3_TRANSFORMER_FILE=$R/q7r.safetensors H3_TASK=ref2va PYTHONPATH=$PYTHONPATH:$SERVER T1443_SERVER=$SERVER
     EXTRA="$R/dit_cache/minimax-h3/audio_encoder_split-weight_wp3/TP1_0_mesh4x8_fp32 $SERVER/ltx_server/worker.py $SERVER/ltx_server/h3.py $SERVER/ltx_server/ref_cutout.py $SERVER/tools/ltx_cases.py $R/frames/ex4-ref-source.jpg"
     case $LABEL in
       R) ;;
       R-off) export MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 \
                MINIMAX_H3_AGMM_MODE=accurate H3_VAE_DECODER_MM_FIDELITY=HiFi4 ;;
       *) echo "T1443_INPUT unknown label $LABEL"; exit 2 ;;
     esac ;;
S) ;;
P) export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors ;;  # task 1443: the two-pass recipe's learned upscaler, a load switch
O) export MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 \
     MINIMAX_H3_AGMM_MODE=accurate H3_VAE_DECODER_MM_FIDELITY=HiFi4 ;;
sdpa) export MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 ;;
sdpa2) export MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 ;;  # the SDPA matmul alone at HiFi2 on top of as served
qkv) export MINIMAX_H3_QKV_MM_FIDELITY=hifi4 ;;
ffup) export MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 ;;
agmm) export MINIMAX_H3_AGMM_MODE=accurate ;;
vaed) export H3_VAE_DECODER_MM_FIDELITY=HiFi4 ;;
*) echo "T1443_INPUT unknown label $LABEL"; exit 2 ;;
esac
# the speed defaults of ours this task turns off: a label sets some (T1443_LOAD_KEYS) and leaves the rest unset, at
# the tree's default (T1443_DEFAULT_KEYS); the driver checks both lists
SET= DEF=
for k in MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_AGMM_MODE H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER; do
  if [ -n "${!k+x}" ]; then SET="$SET $k"; else DEF="$DEF $k"; fi
done
export T1443_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_LOWRES_STEPS$SET" T1443_DEFAULT_KEYS="${DEF# }"
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1443_ROOT=$O T1443_LABEL=$LABEL T1443_CASES=$R/cases.json T1443_FRAMES=$R/frames T1443_PLAN=$PLAN T1443_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/$MODEL_SUB
for f in $H3_TRANSFORMER_FILE $LEAF ${MINIMAX_H3_LOWRES_UPSCALER:-$LEAF} $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $T1443_CASES $R/frames/ex4-first.png $TT_METAL_CACHE $EXTRA; do
  [ -e "$f" ] || { echo "T1443_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1443_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SW="$(env | grep -E '^(H3_SOL|H3_TASK|H3_TRANSFORMER|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|REFINE|DYNAMIC|PROMPT)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1443 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, load switches $SW"; exit 0; }
DRIVER=$D/drive_t1443.py
if [ "${T1443_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1443_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1443_ROOT=$R/tmp/collect T1443_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1443) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1443' $DRIVER 2>/dev/null || { echo "T1443_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1443_COMMIT=$want
export HOME=$O/home T1443_DEADLINE=$((START + BUDGET - 40)) T1443_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1443_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" load_switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1443_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1443 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1443 $LABEL: ok"; exit 0; fi
  echo "T1443 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1443 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1443 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1443_PYTEST_FAIL $LABEL rc=$prc"; exit 6
