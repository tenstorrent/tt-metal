#!/bin/bash
# run1327.sh <label> <budget s, at most 570>|check <plan>
# One blx04 broker job of task #1327 (user order o497, message id 3131): one model load, then the plan's cells
# (drive_t1327.py): first+last-frame clips at 4 Euler forwards, the video decode at tile overlap 64 against 32 from
# the same start noise, each arm a block (warm-up, then the timed seeds), kept as lossless yuv420p frames.
# A structure copy of task #1316's run1316.sh. It runs the ltx-rt head a7d5d4bbed62 (or the commit in sha.<label>, the landing
# head of the default-path run) on task 1140's build worktree t1140-land, whose ttnn and tt_metal sources match it; the
# tree copy, weights cache, kernel cache and pictures are the ones prep1327.sh staged.
#   label v1t  the low-step ErosMax file /home/sulphur/models/v1/v1t.safetensors under serving's ErosMax load
#              (sulphur ltx_server/h3.py at aca13af82): H3_SOL_ATTN=0, MINIMAX_H3_QKV_MM_FIDELITY=hifi2,
#              MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi, MINIMAX_H3_SDPA_MM_FIDELITY=lofi,
#              and MINIMAX_H3_LOWRES_UPSCALER as serving loads it (no clip here calls it).
#   label v1l  the same load; the job of the 15 s cell, with its own output folder.
#   label dfl  the same load on the landing head: the default path, H3_VAE_TILE_OVERLAP unset.
#   label erd  old Eros, served as h3-10eros: the Q7 file with H3_TRANSFORMER_LAYOUT=comfy_pruned and the tree's
#              other defaults (serving sets no fidelity or Sol switch for it). No copy of its weights leaf is left on
#              the box: while the leaf is missing the job builds it at load (T1327_BUILD=1) into this task's cache.
# Set for every clip alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no pipeline warm-up runs anyway). H3_VAE_TILE_OVERLAP is unset at load.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1327; D=$P/t1327
# the tree: ltx-rt a7d5d4bbed62, or the landing head named in sha.<label> (the default-path run)
SHA=$(cat $D/sha.$LABEL 2>/dev/null || echo a7d5d4bbed6274cb676e48094b4731f289cbc369)
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1327_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1327_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1327_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1327_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1327_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_DRAM_PROBE CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC T1327_BUILD T1327_LOAD_KEYS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache H3_TRANSFORMER_LAYOUT=comfy_pruned
UP=
case $LABEL in
v1t | v1l | dfl | sw | df2)
  export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_SOL_ATTN=0
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
  export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors; UP=$MINIMAX_H3_LOWRES_UPSCALER
  export T1327_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER" ;;
erd | ed2)
  export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
  export T1327_LOAD_KEYS="MINIMAX_H3_DYNAMIC_LENGTH H3_TRANSFORMER_LAYOUT" ;;
*) echo "T1327_INPUT unknown label $LABEL"; exit 2 ;;
esac
STEM=$(basename $H3_TRANSFORMER_FILE .safetensors)
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
if [ ! -e "$LEAF" ]; then
  [ $LABEL = erd ] || { echo "T1327_INPUT missing $LEAF"; exit 3; }
  export T1327_BUILD=1
fi
O=$R/out/$LABEL
export T1327_ROOT=$O T1327_LABEL=$LABEL T1327_CASES=$R/casesf.json T1327_FRAMES=$R/frames T1327_PLAN=$PLAN
PICS=
for s in $(echo "$PLAN" | tr ',' '\n' | sed -E 's/^ex4fl-[0-9]+-([0-9]+x[0-9]+)-.*$/\1/' | sort -u); do
  PICS="$PICS $R/frames/ex4-first-$s.png $R/frames/ex4-last-$s.png"
done
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $UP $T1327_CASES $PICS $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1327_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1327_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SWITCHES='^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE|H3_TRANSFORMER_LAYOUT|T1327_BUILD)'
[ "$BUDGET" != check ] || { echo "T1327 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, file $H3_TRANSFORMER_FILE, leaf $([ -e "$LEAF" ] && echo cached || echo to-build), load switches $(env | grep -E "$SWITCHES" | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1327.py
if [ "${T1327_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1327_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1327_ROOT=$R/tmp/collect T1327_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1327) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1327' $DRIVER 2>/dev/null || { echo "T1327_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1327_COMMIT=$want
export HOME=$O/home T1327_DEADLINE=$((START + BUDGET - 40)) T1327_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1327_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" file "$H3_TRANSFORMER_FILE" \
  leaf "$([ -e "$LEAF" ] && echo cached || echo to-build)" load_switches "$(env | grep -E "$SWITCHES" | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1327_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1327 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1327 $LABEL: ok"; exit 0; fi
  echo "T1327 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1327 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1327 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1327_PYTEST_FAIL $LABEL rc=$prc"; exit 6
