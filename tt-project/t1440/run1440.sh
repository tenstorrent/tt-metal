#!/bin/bash
# run1440.sh <label: warm | clips> <budget s, at most 570 | check> <plan: fox> [-]
# Task #1440 (order o569): old Eros (h3-10eros, file key q7a) as served today, task #790's fox text job, on blx04.
# One job, one model load: ltx-rt 74d30a3909cd python on task #1140's build (the pair #1424 runs), text task,
# 1344x768. Label warm only builds the caches (one clip of each shape, nothing kept); label clips renders seeds 0-4
# at 243 and 158 frames as served (arm S) and the 6 s clip with the request serving sent from 11-29 to 12-03 (arm L,
# request keys only), keeping the lossless frames. From task #1424's run1424.sh; the switches below are what
# serving's worker and its old Eros load set today (ltx-server b35b2525b3a0, read only): LTX_TRACED=1,
# MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0; MINIMAX_H3_PROMPT_KEYFRAMES=1 a request.
# Ends itself before the broker's 600 s. Exit 0: the plan is all kept; 7: stopped clean, resumable; 6: failed.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0  # origin/ltx-rt at 22:30 PST 12-06
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1440; D=$P/t1440
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
case "$LABEL" in warm | clips) ;; *) echo "T1440_INPUT label $LABEL"; exit 2 ;; esac
[ "$PLAN" = fox ] || { echo "T1440_INPUT plan $PLAN"; exit 2; }
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1440_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1440_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1440_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1440_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1440_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_PROMPT_KEYFRAMES H3_TASK H3_WARMUP H3_BUCKET_STEP H3_KEEP_VISION_TOWER H3_EROS_R2V
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
# old Eros as serving loads it today: the pruned layout, no low-res first steps, no Sol attention
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 H3_TRANSFORMER_FILE=$R/q7a.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/comfy_pruned_q7a_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1440_ROOT=$O T1440_LABEL=$LABEL T1440_PLAN=$PLAN
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1440_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1440_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SW="$(env | grep -E '^(H3_SOL|H3_TASK|H3_TRANSFORMER|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|REFINE|DYNAMIC|PROMPT)|H3_VAE_DECODER|LTX_)' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1440 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, load switches $SW"; exit 0; }
DRIVER=$D/drive_t1440.py
if [ "${T1440_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1440_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1440_ROOT=$R/tmp/collect T1440_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1440) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1440' $DRIVER 2>/dev/null || { echo "T1440_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1440_COMMIT=$want
export HOME=$O/home T1440_DEADLINE=$((START + BUDGET - 40)) T1440_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1440_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" load_switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1440_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1440 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1440 $LABEL: ok"; exit 0; fi
  echo "T1440 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1440 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1440 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1440_PYTEST_FAIL $LABEL rc=$prc"; exit 6
