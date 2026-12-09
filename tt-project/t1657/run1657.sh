#!/bin/bash
# t1657: one blx04 device job of the timed A/B. Usage: run1657.sh <budget s | check | collect> <sha>:<arms> [<sha>:<arms>]
# Each <sha>:<arms> is one process: the tree copy of that commit (Python only; both trees run on build t1442-build)
# renders its arms as blocks (drive_t1657.py). Served load keys as in t1490/run1490.sh. Ends itself before the budget;
# finished blocks are skipped on a rerun. Exit 0 all done, 7 resumable, 6 test failure, 3 bad input. T1657_OUT: the
# output folder, when not out/ (the job with the serving callbacks writes out2/).
set -o pipefail
START=$(date +%s)
BUDGET=${1:?budget}; shift
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1657; C=/home/smarton/fasth3/data/t1431; D=$P/t1657
B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null); JIT=$C/jit; O=${T1657_OUT:-$R/out}; DRIVER=$D/drive_t1657.py
[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] && [ -n "$BUILD" ] || { echo "T1657_INPUT build t1442 is not done"; exit 3; }
[ $# -ge 1 ] || { echo "T1657_INPUT no <sha>:<arms>"; exit 3; }
for pa in "$@"; do
  SHA=${pa%%:*}; W=$R/tree-${SHA:0:12}
  [ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || { echo "T1657_INPUT no tree copy of $SHA"; exit 3; }
  git -C $B diff --quiet $SHA -- ttnn tt_metal || { echo "T1657_INPUT build t1442 differs from $SHA in ttnn or tt_metal"; exit 3; }
done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
OLD=$P/worktrees/t1140-land  # the kernels in the jit cache were built under this root: the link keeps them warm
if [ -L $OLD ] && [ "$(readlink -f $OLD)" = "$B" ]; then export TT_METAL_RUNTIME_ROOT=$OLD; fi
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
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD MINIMAX_H3_NOISE_DRAW MINIMAX_H3_LOWRES_KEYFRAME_CLEAN \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_PROMPT_KEYFRAMES CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC \
  MINIMAX_H3_CHROMA_RAMP_TRIM MINIMAX_H3_CHROMA_PICTURE_REF MINIMAX_H3_REFINE_COLOR MINIMAX_H3_AGMM_TABLE_FLOOR
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$C/dit_cache
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors
export H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced \
  MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
LEAF=$E/comfy_pruned_v1t_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER $C/cases.json $C/frames/ex4-first.png $DRIVER $TT_METAL_CACHE; do
  [ -e $f ] || { echo "T1657_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1657_INPUT a broken link under $TT_DIT_CACHE_DIR"; exit 3; }
if [ "$BUDGET" = check ]; then echo "T1657 inputs ok: $*"; exit 0; fi
mkdir -p $O/home $R/tmp
if [ "$BUDGET" = collect ]; then  # CPU only: the test collects with a 4x8 mesh in each tree, no device
  for pa in "$@"; do
    SHA=${pa%%:*}; W=$R/tree-${SHA:0:12}; DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1657_collect.py
    cp $DRIVER $DRV
    (cd $R/tmp && PYTHONPATH=$W:$B/ttnn:$B/tools T1657_ROOT=$R/tmp/collect T1657_ARMS=A T1657_DEADLINE=0 python -m pytest -c $W/pytest.ini \
      --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1657 > $R/tmp/collect-${SHA:0:12}.out 2>&1) || { tail -5 $R/tmp/collect-${SHA:0:12}.out; echo "T1657_INPUT collect failed in $SHA"; exit 3; }
    grep -q 'test_t1657\[[^]]*4x8\]' $R/tmp/collect-${SHA:0:12}.out || { echo "T1657_INPUT no 4x8 mesh on the collected test in $SHA"; exit 3; }
    echo "T1657 collect ok: $SHA $(grep -o 'test_t1657\[[^]]*\]' $R/tmp/collect-${SHA:0:12}.out | head -1)"
  done
  exit 0
fi
grep -q '^# READY1657' $DRIVER || { echo "T1657_INPUT the driver is not ready"; exit 3; }
cd $O || exit 3
rm -f $O/stopped
export HOME=$O/home T1657_ROOT=$O T1657_DEADLINE=$((START + BUDGET - 40)) T1657_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
out=0
for pa in "$@"; do
  SHA=${pa%%:*}; ARMS=${pa#*:}; W=$R/tree-${SHA:0:12}; mark=$O/done-${ARMS//,/-}
  [ ! -e $mark ] || { echo "T1657 $ARMS: already done"; continue; }
  left=$((START + BUDGET - $(date +%s)))
  [ $left -ge 230 ] || { echo "T1657 $ARMS: $left s left, not enough for a model load and one block: resumable"; out=7; break; }
  echo "T1657 start $SHA arms=$ARMS left=$left job=$T1657_JOB load1=$(cut -d' ' -f1 /proc/loadavg)"
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1657_job.py
  cp $DRIVER $DRV
  PYTHONPATH=$W:$B/ttnn:$B/tools T1657_ARMS=$ARMS T1657_COMMIT=$SHA timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini \
    --rootdir=$W -sv -p no:cacheprovider --timeout=$((left - 15)) "$DRV" -k test_t1657 2>&1 | tee run.last.log | tee -a run.log
  prc=${PIPESTATUS[0]}
  if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
    [ -e $mark ] || { echo "T1657 $ARMS: passed, blocks left ($(cat $O/stopped 2>/dev/null)): resumable"; out=7; break; }
    echo "T1657 $ARMS: ok"
  elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
    echo "T1657 $ARMS: stopped by the clock or a signal (rc $prc): resumable"; out=7; break
  elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log; then
    echo "T1657 $ARMS: cut by the test's own timeout (rc $prc): resumable"; out=7; break
  else
    echo "T1657_PYTEST_FAIL $ARMS rc=$prc"; out=6; break
  fi
done
exit $out
