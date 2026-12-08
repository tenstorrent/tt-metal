#!/bin/bash
# run1538.sh <label> <budget seconds | check> [<arms, default T,R,S>]
# One device broker job of task 1538: one model load of the low-step ErosMax file, then for each arm one warm-up
# clip and the two kept clips (clip4, clip5) with a first and a last picture, 10 s 1344x768 (drive_t1538.py).
# From task 1534's run1534.sh (commit 69d6b4066474), itself from task 1482's run1482.sh, label v1tl: the same load
# switches, clock and exit codes. Arms here: S as served, T the rewritten text, R the 8 small + 3 full split.
# The label only names the out folder (a new label for a new state of the tree: kept clips are not rendered again);
# every label loads the ErosMax file /home/sulphur/models/v1/v1t.safetensors as serving loads it (run1482.sh's v1tl).
# The Python is the tree W below (this task's own worktree at ltx-rt 48f9f6a47a13, the tree of task 1534's arm S
# without that task's switch commit, which was off by default); the build is the shared build B below, whose
# key commit must match the worktree's C++ sources. The weight and kernel caches are task 1482's, reused warm; the
# driver refuses to convert transformer weights (a cache miss fails the job).
# Load switches, as serving sets them for these modes: H3_SOL_ATTN=0, MINIMAX_H3_QKV_MM_FIDELITY=hifi2,
# MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi, MINIMAX_H3_SDPA_MM_FIDELITY=lofi,
# H3_VAE_TILE_OVERLAP=32, MINIMAX_H3_LOWRES_UPSCALER (the copy under task 1106's data folder, read only) and
# MINIMAX_H3_DYNAMIC_LENGTH=0. Set for every clip alike: LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
# The per-request switches of an arm are set by the driver, none here.
# Kept under /home/smarton/fasth3/data/t1538/out/<label>/: <arm>-clip4.mp4, <arm>-clip5.mp4, their .json records,
# records.jsonl, setup.jsonl, run.log. A clip kept by an earlier job is not rendered again.
# budget `check`: the input checks only, no device, exit 0 when they pass.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; ARMS=${3:-T,R,S}
START=$(date +%s)
D=$(cd "$(dirname "$0")" && pwd); W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1538-tree; TREE=48f9f6a47a13
# Task 1140's build (the one task 1482's jobs ran against): its build inputs are those of KEY, the build key of ltx-rt's tip.
KEY=1544d8031e07; B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land
R=/home/smarton/fasth3/data/t1538; O=$R/out/$LABEL
C=/home/smarton/fasth3/data/t1482  # task 1482's caches: weights under dit_cache, kernels under jit
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
# pytest takes the mesh_device fixtures from the tree's conftest.py only for a test file inside the tree, so the
# driver runs from a copy there (untracked; the clean-tree check below reads models, ttnn and tt_metal only)
DRIVER=$W/tt-project/t1538/drive_t1538.py
mkdir -p $W/tt-project/t1538 && cp -f $D/drive_t1538.py $DRIVER.new && mv -f $DRIVER.new $DRIVER || { echo "T1538_INPUT no driver copy at $DRIVER"; exit 3; }
STEM=v1t
case $LABEL in
'' | *[!A-Za-z0-9_.-]* | .*) echo "T1538_INPUT label '$LABEL': letters, digits, _ . - only"; exit 2 ;;
esac
[ -n "${ARMS//,/}" ] || { echo "T1538_INPUT no arm in '$ARMS'"; exit 2; }
for a in ${ARMS//,/ }; do
  case $a in S | T | R) ;; *) echo "T1538_INPUT unknown arm $a (S T R)"; exit 2 ;; esac
done
case $BUDGET in
check) ;;
'' | *[!0-9]*) echo "T1538_INPUT budget '$BUDGET' is not seconds"; exit 2 ;;
*) [ "$BUDGET" -le 570 ] && [ "$BUDGET" -ge 120 ] || { echo "T1538_INPUT budget $BUDGET outside 120..570"; exit 2; } ;;
esac
[ -e $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py ] || { echo "T1538_INPUT no tree at $W"; exit 3; }
[ "$(cat /home/smarton/fasth3/tt-metal/tt-project/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1538_INPUT task 1140's build is not finished clean"; exit 3; }
git -C $B diff --quiet $KEY -- ttnn tt_metal || { echo "T1538_INPUT the build tree's ttnn or tt_metal differs from $KEY"; exit 3; }
git -C $W diff --quiet $KEY -- ttnn tt_metal || { echo "T1538_INPUT the worktree's ttnn or tt_metal differs from the build's commit $KEY"; exit 3; }
# The tree must be ltx-rt $TREE exactly, with no local change to the model code.
[ "$(git -C $W rev-parse --short=12 HEAD)" = $TREE ] && git -C $W diff --quiet HEAD -- models ttnn tt_metal ||
  { echo "T1538_INPUT the tree at $W is not a clean $TREE"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$C/jit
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
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_PROMPT_KEYFRAMES MINIMAX_H3_REFINE_COLOR CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC \
  MINIMAX_H3_LAST_ANCHOR
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$C/dit_cache
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
export H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
export T1538_ROOT=$O T1538_LABEL=$LABEL T1538_ARMS=$ARMS T1538_IN=$D/in
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162 $MINIMAX_H3_LOWRES_UPSCALER \
  $T1538_IN/prompt.txt $T1538_IN/prompt-T-clip4.txt $T1538_IN/prompt-T-clip5.txt $T1538_IN/mid.jpg $T1538_IN/last.jpg $DRIVER $PY $TT_METAL_CACHE $W/pytest.ini $W/conftest.py; do
  [ -e "$f" ] || { echo "T1538_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1538_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
grep -q '^# READY1538' $DRIVER || { echo "T1538_INPUT the driver $DRIVER is not ready"; exit 3; }
SWITCHES=$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')
[ "$BUDGET" != check ] || { echo "T1538 check ok: $LABEL, tree $W at $(git -C $W rev-parse --short=12 HEAD), build $KEY, arms $ARMS, file $H3_TRANSFORMER_FILE, load switches $SWITCHES"; exit 0; }
mkdir -p $O/home $R/tmp || exit 3
if [ "${T1538_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  rc=0
  (cd $R/tmp && T1538_DEADLINE=0 "$PY" -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRIVER" -k test_t1538) || rc=$?
  exit $rc
fi
left=$((START + BUDGET - $(date +%s)))
cd $O || exit 3
for f in stopped done; do [ ! -e $O/$f ] || mv -f $O/$f $O/$f.old; done
export HOME=$O/home T1538_DEADLINE=$((START + BUDGET - 40)) T1538_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" tree "$W" head "$(git -C $W rev-parse --short=12 HEAD)" build "$KEY" left "$left" job "$T1538_JOB" \
  cache "$TT_DIT_CACHE_DIR" arms "$ARMS" file "$H3_TRANSFORMER_FILE" load_switches "$SWITCHES"
timeout --foreground -k 10 $((left - 5)) "$PY" -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRIVER" -k test_t1538 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1538 $LABEL: ok"; exit 0; fi
  echo "T1538 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1538 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1538 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1538_PYTEST_FAIL $LABEL rc=$prc"; exit 6
