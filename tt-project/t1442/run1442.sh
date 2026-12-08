#!/bin/bash
# run1442.sh <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1442 (user msgs 3552, 3613): one model load, then the plan's clips (drive_t1442.py) at
# 1344x768 from the same start noise as task 1422's clips, kept as lossless yuv420p frames. Tree: the ltx-rt tip
# 74d30a3909cd (this task's own build worktree t1442-build at that commit; the tree copy, kernel cache and
# weights cache prep1442.sh staged). Rule: /home/smarton/fasth3/private/eros-adapters/RULE.txt.
# Model under every label: the ErosMax 50-step file v1n as the regular H3 folder hybrid1442.sh built (task 1123's
# recipe), with a step adapter merged by the tree's MiniMaxH3TurboPipeline at strength 1.0 (the adapter's card).
# Set at load under every label: H3_SOL_ATTN=0 (every forward dense, as serving runs adapter modes),
# MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
#   label L   LightX2V adapter (4 forwards, shifts 6/3) with the speed defaults on by switch, as serving builds
#             ErosMax and its hidden twin h3-10eros-max-nt-lx: MINIMAX_H3_QKV_MM_FIDELITY=hifi2,
#             MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi, MINIMAX_H3_SDPA_MM_FIDELITY=lofi,
#             H3_VAE_TILE_OVERLAP=32.
#   label Lo  LightX2V adapter with the four off, as task 1422's arm O set them: MINIMAX_H3_AGMM_MODE=accurate,
#             MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2, MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 (QKV hifi2), H3_VAE_TILE_OVERLAP=64,
#             MINIMAX_H3_STEP_CACHE=0, H3_VAE_ASSEMBLE_BESIDE_DECODE=0.
#   labels Ls, Lf, La, Lv (coordinator's order of 12:52 PST 12-07: "L with each of the four speed defaults off one at
#             a time"): label L with exactly one switch changed to Lo's value: Ls MINIMAX_H3_SDPA_MM_FIDELITY=hifi2
#             (attention matmul), Lf MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 (feed-forward matmul), La
#             MINIMAX_H3_AGMM_MODE=accurate (all-gather matmul), Lv H3_VAE_TILE_OVERLAP=64 (decode overlap).
#   label H   HyperFlow adapter (8 forwards, shifts 12/3) as h3-hyperflow is served: no matmul switch (the tree's own
#             for a regular folder: accurate all-gather, HiFi2 matmuls), the VAE's own decode overlap (64).
# The cached transformer weights (a leaf per adapter, shared by L and Lo) are ours: the first job that misses a leaf
# converts and writes it, then ends by its clock (exit 7); the next job of the label renders.
# Per request the driver sets MINIMAX_H3_LOWRES_STEPS=0, MINIMAX_H3_PROMPT_KEYFRAMES, MINIMAX_H3_PROMPT_REUSE=0 and,
# for L and Lo, MINIMAX_H3_SAMPLER=euler.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1442; D=$P/t1442; RO=$R
B=$P/worktrees/t1442-build; BUILD=$(cat $D/COMMIT.build 2>/dev/null); JIT=$RO/jit   # this task's own build (build1442.sh): t1140-land was swept at 13:23 PST 12-07
[ "$(cat $D/build1442.done 2>/dev/null)" = 0 ] && [ -n "$BUILD" ] || { echo "T1442_INPUT this task's build (build1442.sh) is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1442_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1442_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1442_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1442_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$RO/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
# The kernel cache in $JIT was built under the old build path: each kernel's build hash holds the -I paths and its
# dependency list the source paths. A link old path -> this build (seqc1442.sh) and the old root string keep it warm.
OLD=$P/worktrees/t1140-land
if [ -L $OLD ] && [ "$(readlink -f $OLD)" = "$B" ]; then export TT_METAL_RUNTIME_ROOT=$OLD; else echo "T1442 note: no link $OLD -> $B: kernels compile cold under the new root"; fi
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
export MINIMAX_H3_MODEL_PATH=$R/h3-layout/v1n MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache-v1n
A=/home/smarton/models/lightx2v-h3-turbo
export H3_SOL_ATTN=0 T1442_OWN_LEAF=1
export T1442_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_DYNAMIC_LENGTH"
case $LABEL in
L | Lo | Ls | Lf | La | Lv | L3 | Ls3)
  export T1442_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  LEAFNAME=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
H)
  export T1442_ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
  LEAFNAME=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
*) echo "T1442_INPUT unknown label $LABEL"; exit 2 ;;
esac
case $LABEL in
L | Ls | Lf | La | Lv | L3 | Ls3)   # L3: label L's load, 3 forwards on the pipeline's own shift-6 grid (coordinator, 13:00 PST 12-07)
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi \
    MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
  case $LABEL in  # one of the four at Lo's value
  Ls | Ls3) export MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 ;;
  Lf) export MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 ;;
  La) export MINIMAX_H3_AGMM_MODE=accurate ;;
  Lv) export H3_VAE_TILE_OVERLAP=64 ;;
  esac
  T1442_LOAD_KEYS="$T1442_LOAD_KEYS MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY H3_VAE_TILE_OVERLAP" ;;
Lo)
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 \
    MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 H3_VAE_TILE_OVERLAP=64 MINIMAX_H3_STEP_CACHE=0 H3_VAE_ASSEMBLE_BESIDE_DECODE=0
  T1442_LOAD_KEYS="$T1442_LOAD_KEYS MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY H3_VAE_TILE_OVERLAP MINIMAX_H3_STEP_CACHE H3_VAE_ASSEMBLE_BESIDE_DECODE" ;;
H) ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAFDIR=$E/$LEAFNAME; LEAF=$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
LEAFSTATE=$([ -e $LEAF ] && echo converted || echo "not converted yet: this job converts and writes it")
O=$RO/out/$LABEL
export T1442_ROOT=$O T1442_LABEL=$LABEL T1442_CASES=$R/cases.json T1442_FRAMES=$R/frames T1442_PLAN=$PLAN T1442_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $T1442_ADAPTER $MINIMAX_H3_MODEL_PATH/SOURCE.json $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC \
  $T1442_CASES $T1442_FRAMES/ex4-first.png $T1442_FRAMES/ex4-last.png $T1442_FRAMES/ex6-first.png $T1442_FRAMES/ex6-last.png $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1442_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1442_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1442 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, model $MINIMAX_H3_MODEL_PATH, adapter $T1442_ADAPTER, leaf $LEAFSTATE, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE|H3_VAE_ASSEMBLE)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1442.py
if [ "${T1442_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1442_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $RO/tmp && T1442_ROOT=$RO/tmp/collect T1442_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1442) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1442' $DRIVER 2>/dev/null || { echo "T1442_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $RO/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
[ -e $LEAF ] || for s in $LEAFDIR/.*.staging-*; do [ ! -d "$s" ] || rm -rf "$s"; done  # a killed leaf build's leftovers
export T1442_COMMIT=$want
export HOME=$O/home T1442_DEADLINE=$((START + BUDGET - 40)) T1442_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1442_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" model "$MINIMAX_H3_MODEL_PATH" adapter "$T1442_ADAPTER" leaf "$LEAFSTATE" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE|H3_VAE_ASSEMBLE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1442_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1442 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1442 $LABEL: ok"; exit 0; fi
  echo "T1442 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1442 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1442 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1442_PYTEST_FAIL $LABEL rc=$prc"; exit 6
