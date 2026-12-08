#!/bin/bash
# run1508.sh <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1508: one model load, then the plan's clips (drive_t1508.py) at 1344x768 on task
# 1442's request (hedgehog ex4, first+last, 10 s) from the start noise of that task's clips, kept as lossless
# yuv420p frames. A copy of task 1442's run1442.sh: the same tree copy (ltx-rt tip 74d30a3909cd in task 1442's data
# folder), the same build (worktree t1442-build; nothing is built here), the same python and kernel cache
# (/home/smarton/fasth3/data/t1442/jit, which this job also writes new kernels to), the same guards.
# Model under every label: a hybrid H3 folder with the LightX2V adapter merged by the tree's MiniMaxH3TurboPipeline at
# strength 1.0. Set at load under every label: H3_SOL_ATTN=0, MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, and task 1442's label L switches: MINIMAX_H3_QKV_MM_FIDELITY=hifi2,
# MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi, MINIMAX_H3_SDPA_MM_FIDELITY=lofi,
# H3_VAE_TILE_OVERLAP=32.
#   label ML     the Mystic fuse folder /home/smarton/fasth3/data/t1508/h3-layout/v1nm025 (hybrid1508.sh) and this
#                task's cache folder dit_cache-v1nm025; exactly label L's switches, no upscaler. One-pass clips.
#                Its LightX2V weight leaf is ours (T1508_OWN_LEAF=1, as run1442.sh set it for every label): the job
#                that misses it converts and writes it, then ends by its clock (exit 7); the next ML job renders.
#   label 2pL3   task 1442's v1n folder and its cache folder (read only: T1508_OWN_LEAF=0, a miss fails the load);
#                label L3's switches (= L's) and MINIMAX_H3_LOWRES_UPSCALER (the learned latent upscaler, built at
#                load). Two-pass clips.
#   label 2pLs3  the same with MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 (label Ls3's switches) and the upscaler.
# Per request the driver sets MINIMAX_H3_PROMPT_KEYFRAMES=1, MINIMAX_H3_PROMPT_REUSE=0, MINIMAX_H3_SAMPLER=euler and
# either MINIMAX_H3_LOWRES_STEPS=0 (one pass) or the two-pass keys (see drive_t1508.py).
# Outputs: /home/smarton/fasth3/data/t1508/out/<label>/. No disk check here: device-lint runs it at submit.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0
START=$(date +%s)
# R: task 1442's data (tree copy, kernel cache, cases, pictures, the v1n folder and its cache folder).
# RO: this task's data (outputs, tmp, the v1nm025 folder and its cache folder). D0: task 1442's build records.
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1442; D=$P/t1508; D0=$P/t1442; RO=/home/smarton/fasth3/data/t1508
B=$P/worktrees/t1442-build; BUILD=$(cat $D0/COMMIT.build 2>/dev/null); JIT=$R/jit   # task 1442's build (build1442.sh), reused as it is
[ "$(cat $D0/build1442.done 2>/dev/null)" = 0 ] && [ -n "$BUILD" ] || { echo "T1508_INPUT task 1442's build (build1442.sh) is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1508_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1508_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1508_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1508_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$RO/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
# The kernel cache in $JIT was built under the old build path: each kernel's build hash holds the -I paths and its
# dependency list the source paths. A link old path -> this build (seqc1442.sh) and the old root string keep it warm.
OLD=$P/worktrees/t1140-land
if [ -L $OLD ] && [ "$(readlink -f $OLD)" = "$B" ]; then export TT_METAL_RUNTIME_ROOT=$OLD; else echo "T1508 note: no link $OLD -> $B: kernels compile cold under the new root"; fi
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
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_PROMPT_KEYFRAMES CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
A=/home/smarton/models/lightx2v-h3-turbo
export H3_SOL_ATTN=0
export T1508_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_DYNAMIC_LENGTH"
UPSCALER=
case $LABEL in
ML)   # the Mystic fuse folder and this task's own cache folder: the leaf is ours to write
  export MINIMAX_H3_MODEL_PATH=$RO/h3-layout/v1nm025 TT_DIT_CACHE_DIR=$RO/dit_cache-v1nm025 T1508_OWN_LEAF=1 ;;
2pL3 | 2pLs3)   # task 1442's v1n folder and cache folder: read only
  export MINIMAX_H3_MODEL_PATH=$R/h3-layout/v1n TT_DIT_CACHE_DIR=$R/dit_cache-v1n T1508_OWN_LEAF=0
  UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors ;;
*) echo "T1508_INPUT unknown label $LABEL"; exit 2 ;;
esac
export T1508_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
LEAFNAME=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
# task 1442's label L switches (its labels L and L3 load alike); 2pLs3 has the attention matmul at hifi2 as its Ls3
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi \
  MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
[ $LABEL != 2pLs3 ] || export MINIMAX_H3_SDPA_MM_FIDELITY=hifi2
T1508_LOAD_KEYS="$T1508_LOAD_KEYS MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY H3_VAE_TILE_OVERLAP"
if [ -n "$UPSCALER" ]; then
  export MINIMAX_H3_LOWRES_UPSCALER=$UPSCALER
  T1508_LOAD_KEYS="$T1508_LOAD_KEYS MINIMAX_H3_LOWRES_UPSCALER"
fi
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAFDIR=$E/$LEAFNAME; LEAF=$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
LEAFSTATE=$([ -e $LEAF ] && echo converted || echo "not converted yet: this job converts and writes it")
# a leaf that is not ours is never written: without it the load would fail in the job, so nothing is submitted
[ $T1508_OWN_LEAF = 1 ] || [ -e $LEAF ] || { echo "T1508_INPUT missing $LEAF (label $LABEL only reads task 1442's leaf)"; exit 3; }
O=$RO/out/$LABEL
export T1508_ROOT=$O T1508_LABEL=$LABEL T1508_CASES=$R/cases.json T1508_FRAMES=$R/frames T1508_PLAN=$PLAN T1508_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $T1508_ADAPTER $MINIMAX_H3_MODEL_PATH/SOURCE.json $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $UPSCALER \
  $T1508_CASES $T1508_FRAMES/ex4-first.png $T1508_FRAMES/ex4-last.png $T1508_FRAMES/ex6-first.png $T1508_FRAMES/ex6-last.png $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1508_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1508_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1508 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, model $MINIMAX_H3_MODEL_PATH, adapter $T1508_ADAPTER, leaf $LEAFSTATE, own leaf $T1508_OWN_LEAF, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE|H3_VAE_ASSEMBLE)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1508.py
if [ "${T1508_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1508_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $RO/tmp && T1508_ROOT=$RO/tmp/collect T1508_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1508) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1508' $DRIVER 2>/dev/null || { echo "T1508_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $RO/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
# a killed leaf build's leftovers, in our own cache folder only
[ $T1508_OWN_LEAF != 1 ] || [ -e $LEAF ] || for s in $LEAFDIR/.*.staging-*; do [ ! -d "$s" ] || rm -rf "$s"; done
export T1508_COMMIT=$want
export HOME=$O/home T1508_DEADLINE=$((START + BUDGET - 40)) T1508_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1508_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" model "$MINIMAX_H3_MODEL_PATH" adapter "$T1508_ADAPTER" leaf "$LEAFSTATE" own_leaf "$T1508_OWN_LEAF" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE|H3_VAE_ASSEMBLE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1508_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1508 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1508 $LABEL: ok"; exit 0; fi
  echo "T1508 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1508 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1508 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1508_PYTEST_FAIL $LABEL rc=$prc"; exit 6
