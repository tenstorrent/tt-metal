#!/bin/bash
# run1388.sh <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1388 (user orders o496 and o497, message ids 3142 and 3131): one model load, then the
# plan's 10 s 1344x768 first+last-frame clips of case ex4 (drive_t1388.py, a copy of task #1367's driver), arm after
# arm, each from the seed's own start noise, kept as lossless yuv420p frames. A copy of run1367.sh.
# Tree: the copy of this task's head 8f7435b42188 (ltx-rt 2e9396fa9340 plus the refine pass for a file with PDD
# heads), or of ltx-rt 2e9396fa9340 itself for label v1tb, under /home/smarton/fasth3/data/t1388 (prep1388.sh), run
# on task 1140's build.
#   label  q7a   old Eros (serving's h3-10eros): q7a.safetensors in the data folder, a link to our verified copy of
#                10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors (prep1388.sh says why), with serving's load switches
#                (OFF_ENV): MINIMAX_H3_LOWRES_STEPS=0 and H3_SOL_ATTN=0, plus the learned upscaler's file (a load
#                switch); its DiT cache leaf is serving's, linked read only. Arms: a31 (3 small + 1 full), b41 (4 small
#                + 1 full), tx (served's one pass, MINIMAX_H3_PROMPT_KEYFRAMES=0), sv (as served)
#                and, from RULE-2P.txt's addition of 12-05 22:08 PST: a31t (a31 with MINIMAX_H3_PROMPT_KEYFRAMES=0),
#                f24 (served's request with 3 small forwards and the learned upscale, the last forward at full
#                size from the file's node 24, no refine pass) and f24t (f24 with MINIMAX_H3_PROMPT_KEYFRAMES=0)
#          v1t   ErosMax, /home/sulphur/models/v1/v1t.safetensors, with serving's load switches for h3-10eros-max:
#                H3_SOL_ATTN=0 and BASE_MATMUL_ENV, plus the upscaler's file; arm 2p4 (4 small + 3 full, LCM) on the head
#          v1tb  the same on ltx-rt 2e9396fa9340: the clip the head's must equal by hash
#          q7am  the q7al test again on the landed head 71afe9c2c8b1 (ltx-rt c66a4ba22f62, the token refiner's
#                rows, plus the two commits as rebased by ttp push)
#          q7al  q7a on the landing head 1f9728c08566 (ltx-rt f0920c13c067 plus old Eros's 3-forward grid 0 8 24 32
#                and its 32 px decode cell): the plain 3-forward request (arm h3t) must equal job 263's h3c latent
#                and h3co frames by hash, served's 4-forward request (svr) job 245's
# Per request the driver sets its arm's keys (MINIMAX_H3_LOWRES_STEPS, _SCALE, _UPSCALE, MINIMAX_H3_REFINE_STEPS/_DENOISE,
# MINIMAX_H3_SAMPLER, MINIMAX_H3_PROMPT_KEYFRAMES) and puts the load value of MINIMAX_H3_LOWRES_STEPS back after the clip.
# Set for every clip alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
HEAD_SHA=8f7435b421881cebe048b541a5cf432f2ea2b7d3; BASE_SHA=2e9396fa93401a5417cbdcd59b87b8f5cd665f2c
LAND_SHA=1f9728c085661fbdeda58b33bd0533edae5f308c; LANDED_SHA=71afe9c2c8b117ff101fdb7cd53a928335fcd8b8
case $LABEL in v1tb) SHA=$BASE_SHA ;; q7al) SHA=$LAND_SHA ;; q7am) SHA=$LANDED_SHA ;; *) SHA=$HEAD_SHA ;; esac
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1388; D=$P/t1388
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1388_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1388_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1388_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1388_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1388_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
case $LABEL in
v1t | v1tb) STEM=v1t; export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
  export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
  export T1388_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER" ;;
v1tm) STEM=v1t; export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors
  export T1388_LOAD_KEYS="H3_SOL_ATTN" ;;
q7a | q7al | q7am) STEM=q7a; export H3_TRANSFORMER_FILE=$R/q7a.safetensors
  export MINIMAX_H3_LOWRES_STEPS=0
  export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
  export T1388_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_UPSCALER" ;;
q7ah) STEM=q7a; export H3_TRANSFORMER_FILE=/home/sulphur/models/q7/q7a.safetensors
  export MINIMAX_H3_LOWRES_STEPS=0
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=accurate
  export T1388_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_AGMM_MODE" ;;
*) echo "T1388_INPUT unknown label $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1388_ROOT=$O T1388_LABEL=$LABEL T1388_CASES=$R/cases.json T1388_FRAMES=$R/frames T1388_PLAN=$PLAN T1388_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $H3_TRANSFORMER_FILE $LEAF ${MINIMAX_H3_LOWRES_UPSCALER:-$LEAF} $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $T1388_CASES $R/frames/ex4-first.png $R/frames/ex4-last.png $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1388_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1388_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SW="$(env | grep -E '^(H3_SOL|H3_TRANSFORMER|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|REFINE|DYNAMIC|PROMPT)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1388 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, load switches $SW"; exit 0; }
DRIVER=$D/drive_t1388.py
if [ "${T1388_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1388_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1388_ROOT=$R/tmp/collect T1388_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1388) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1388' $DRIVER 2>/dev/null || { echo "T1388_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1388_COMMIT=$want
export HOME=$O/home T1388_DEADLINE=$((START + BUDGET - 40)) T1388_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1388_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" load_switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1388_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1388 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1388 $LABEL: ok"; exit 0; fi
  echo "T1388 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1388 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1388 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1388_PYTEST_FAIL $LABEL rc=$prc"; exit 6
