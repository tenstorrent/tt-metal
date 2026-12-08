#!/bin/bash
# run1466.sh <label> <budget s, at most 570>|check <plan> [srv|srv=<plan>|-]
# One blx04 broker job of task #1466 (user order, message ids 3131 and 3552; head dip, RULE.txt Addendum 12): one
# model load of the low-step ErosMax file /home/sulphur/models/v1/v1t.safetensors, then the plan's requests of
# drive_t1466.py on task 1342's twin (the card's two-pass request with the authors' noise, hedgehog ex4, seed 44,
# 22 frames, 1344x768): 'free' (free-running), 'fed' (every forward sees the authors' x-in), and Addendum 13's 'sfed'
# (the picture free, the authors' sound fed) and 'vfed' (the authors' picture fed, the sound free), with the input and
# the clean estimate x0 of every forward saved as npy. A copy of task #1342's run1342.sh with the names changed, on
# the same ltx-rt commit 1f60777b73a1, with task 1442's build as task #1462's run1462.sh uses it (t1140-land is now
# a link to it). Read in place, never written by this script: task 1342's weights cache, kernel cache and the
# authors' files under /home/smarton/fasth3/data/t1342 (ledger record 7394). Written: /home/smarton/fasth3/data/t1466.
#   label full every matmul speed default of ours off (the switches-off twin).
#   label srv  serving's ErosMax load (sulphur ltx_server/h3.py at aca13af82): H3_SOL_ATTN=0,
#              MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi,
#              MINIMAX_H3_SDPA_MM_FIDELITY=lofi.
# Fourth argument srv with label full: once full's plan is kept, the same plan runs under label srv in the same job
# if at least 200 s of the budget are left (a second load); its result never changes the job's exit. srv=<plan>: the
# same, with that plan under label srv instead of full's.
# Set for every request alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, MINIMAX_H3_LOWRES_UPSCALER (the two-pass request needs it).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
ALSO=; ALSOPLAN=$PLAN
case "$OPT" in srv) ALSO=srv; OPT= ;; srv=?*) ALSO=srv; ALSOPLAN=${OPT#srv=}; OPT= ;; esac
SHA=1f60777b73a1718de9c4b0f5ce8f29cd6f610751
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1466; D=$P/t1466; RO=$R
C=/home/smarton/fasth3/data/t1342  # the twin's caches and the authors' files, read in place
B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null); JIT=$C/jit  # task 1442's build: t1140-land was swept at 13:23 PST 12-07
[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] && [ -n "$BUILD" ] || { echo "T1466_INPUT task 1442's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1466_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1466_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1466_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1466_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$RO/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
# the kernel cache is keyed by the root path: keep the old root's name so task 1342's kernels are hits
OLD=$P/worktrees/t1140-land
if [ -L $OLD ] && [ "$(readlink -f $OLD)" = "$B" ]; then export TT_METAL_RUNTIME_ROOT=$OLD; else echo "T1466 note: no link $OLD -> $B: kernels compile cold under the new root"; fi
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
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD MINIMAX_H3_LOWRES_KEYFRAME_CLEAN \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_PROMPT_KEYFRAMES CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$C/dit_cache
case $LABEL in
srv | full) STEM=v1t ;;
*) echo "T1466_INPUT unknown label $LABEL"; exit 2 ;;
esac
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
export T1466_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER"
export H3_SOL_ATTN=0
if [ $LABEL = full ]; then
  # every matmul speed default of ours off; adaLN precompute stays at its default so the cached weights load as a hit
  export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 H3_VAE_DECODER_MM_FIDELITY=HiFi4
  T1466_LOAD_KEYS="$T1466_LOAD_KEYS H3_VAE_DECODER_MM_FIDELITY"
fi
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$RO/out/$LABEL
export T1466_ROOT=$O T1466_LABEL=$LABEL T1466_REF=$C/ref/ex4-s44-f22-card T1466_PROMPT=/home/smarton/fasth3/data/t1124/ex4-prompt.txt \
  T1466_IMAGE=$C/ref/ex4-s44-f22-card/start-picture.png T1466_PLAN=$PLAN T1466_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER \
  $T1466_PROMPT $T1466_IMAGE $T1466_REF/p1-noise-video.npy $T1466_REF/p1-noise-audio.npy $T1466_REF/p2-noise-video.npy $T1466_REF/p2-noise-audio.npy $T1466_REF/p1-stepnoise6-video.npy $T1466_REF/p2-stepnoise1-video.npy $T1466_REF/p1-sigmas.npy $T1466_REF/p2-sigmas.npy $T1466_REF/p2-up-video.npy $T1466_REF/p1-x-in-7-video.npy $T1466_REF/p1-x-in-7-audio.npy \
  $T1466_REF/p2-x-in-2-video.npy $T1466_REF/p2-x-in-2-audio.npy $T1466_REF/p1-x0-7-video.npy $T1466_REF/p1-x0-7-audio.npy $T1466_REF/p2-x0-2-video.npy $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1466_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1466_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1466 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}${ALSO:+, then label srv with plan $ALSOPLAN if 200 s are left}, file $H3_TRANSFORMER_FILE, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1466.py
if [ "${T1466_ROWMAP:-}" = 1 ]; then  # CPU only: the row-mapping test of step 2 (rowmap1466.py), no device opened
  cd $RO/tmp && exec python -B -u $D/rowmap1466.py
fi
if [ "${T1466_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1466_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $RO/tmp && T1466_ROOT=$RO/tmp/collect T1466_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1466) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1466' $DRIVER 2>/dev/null || { echo "T1466_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $RO/tmp; cd $O || exit 3
for f in stopped done; do [ ! -e $O/$f ] || mv -f $O/$f $O/$f.old; done
export T1466_COMMIT=$want
export HOME=$O/home T1466_DEADLINE=$((START + BUDGET - 40)) T1466_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1466_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" file "$H3_TRANSFORMER_FILE" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1466_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1466 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then
    echo "T1466 $LABEL: ok"
    if [ "$ALSO" = srv ] && [ $LABEL = full ]; then  # the as-served twin, only if the time left allows a second load
      left2=$((START + BUDGET - $(date +%s)))
      if [ $left2 -ge 200 ]; then
        bash $D/run1466.sh srv $((left2 - 5)) "$ALSOPLAN" -; echo "T1466 srv in the same job: rc $? (it never changes the job's exit)"
      else
        echo "T1466 srv not run: $left2 s of the budget left, under 200"
      fi
    fi
    exit 0
  fi
  echo "T1466 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1466 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1466 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1466_PYTEST_FAIL $LABEL rc=$prc"; exit 6
