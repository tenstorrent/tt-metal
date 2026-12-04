#!/bin/bash
# run1297.sh <label> <budget seconds, at most 570>|check <plan> <tree sha12>
# Task #1297 (the user's order, message id 3033): one blx04 job of the switch tests on a tree copy of the head to be
# pushed. A plan is a list of parts, each its own pytest process with one model load. A part that passed leaves
# <part>.done under the label's folder, and a later job of the label runs only the parts still open.
#   tree    the tree's two device tests: task (test_task_switch_renders_each_way: start picture -> reference picture
#           -> start picture on ErosMax, the vision tower dropped at each switch), then weights
#           (test_transformer_file_switch_renders_each_way: ErosMax -> Mystic -> ErosMax).
#   seq     drive_t1297.py with serving's own calls of ltx-server 9c22d25fa (task 1290's archive copy): seq (ErosMax,
#           Mystic after h3_dit_swap, ErosMax after h3_dit_swap back, a reference render after h3_task_swap to
#           ref2va, ErosMax after h3_task_swap back), then freshref (a pipeline built with task ref2va: the
#           reference clip's fresh-load twin).
#   refill  the driver's task part with ltx-server 92c215187 (sulphur's change that refills the table itself).
#   mystic  one fresh Mystic clip (only when this build's fresh ErosMax clip differs from task 1290's).
# T1297_COLLECT=1 only collects the plan's tests (CPU only). Exit 0: every part of the plan has passed; 7: the clock
# or a signal cut it and the next job goes on; 6: a part failed; 3: an input is missing; 2: usage.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; TREE=${4:?tree sha12}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1297; R0=/home/smarton/fasth3/data/t1290; D=$P/t1297
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
STEM=v1t
case $PLAN in
  tree) PARTS="task weights"; SERVER= ;;
  seq) PARTS="seq freshref"; SERVER=$R0/ltx-server-9c22d25fa ;;
  refill) PARTS="task"; SERVER=$R/ltx-server-92c215187 ;;
  mystic) PARTS="mystic"; SERVER=$R0/ltx-server-9c22d25fa; STEM=v1tm025 ;;
  *) echo "T1297_USAGE plan $PLAN is none of tree, seq, refill, mystic"; exit 2 ;;
esac
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1297_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-$TREE
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1297_USAGE budget $BUDGET is over 570 s"; exit 2; }
SHA=$(cat $W/COMMIT 2>/dev/null)
[ -n "$SHA" ] && [ "${SHA:0:12}" = "$TREE" ] || { echo "T1297_INPUT no tree copy of $TREE at $W"; exit 3; }
want=$SHA
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1297_INPUT the build worktree's ttnn or tt_metal differs from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || {
  echo "T1297_INPUT the build $BUILD is not the build of $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools${SERVER:+:$SERVER} PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_SOL_POOLED H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY \
  MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE H3_SERVES_T2V H3_TASK H3_WARMUP H3_BUCKET_STEP H3_KEEP_VISION_TOWER
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
export T1297_FILE_v1t=/home/sulphur/models/v1/v1t.safetensors T1297_FILE_v1tm025=/home/sulphur/models/v1/v1tm025.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
# serving's load switches for these modes
export H3_SOL_ATTN=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi \
  MINIMAX_H3_SDPA_MM_FIDELITY=lofi
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
leaf() { echo $E/comfy_pruned_$1_$(stat -Lc %s /home/sulphur/models/v1/$1.safetensors 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; }
O=$R/out/$LABEL
export T1297_ROOT=$O T1297_CASES=$R0/cases.json T1297_PICTURE=$R0/frames/ex4-first-1344x768.png
export MINIMAX_H3_SWITCH_FILES=$T1297_FILE_v1t,$T1297_FILE_v1tm025
for f in $T1297_FILE_v1t $T1297_FILE_v1tm025 $(leaf v1t) $(leaf v1tm025) $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so \
    $MINIMAX_H3_MODEL_PATH/transformer $MINIMAX_H3_MODEL_PATH/transformer_ref $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP \
    $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
    $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/audio_encoder_split-weight_wp3/TP1_0_mesh4x8_fp32 \
    $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 $ENC ${SERVER:+$SERVER/ltx_server/hotswap.py $SERVER/ltx_server/worker.py} \
    $T1297_CASES $T1297_PICTURE $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1297_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1297_INPUT a broken link in $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || {
  echo "T1297 check ok: $LABEL plan $PLAN on $SHA, build $BUILD, server ${SERVER:-none}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
  exit 0; }

DRIVER=$D/drive_t1297.py
TESTS=$W/models/tt_dit/tests/models/minimax_h3
treetest() { case $1 in task) echo $TESTS/test_transformer_switch_minimax_h3.py::test_task_switch_renders_each_way ;;
  weights) echo $TESTS/test_transformer_switch_minimax_h3.py::test_transformer_file_switch_renders_each_way ;; esac; }
[ $PLAN != tree ] || export PYTHONPATH=$PYTHONPATH:$D
PYT="python -u -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider"
if [ -n "$T1297_COLLECT" ]; then
  mkdir -p $R/tmp; rc=0
  for part in $PARTS; do
    if [ $PLAN = tree ]; then
      (cd $R/tmp && $PYT -q -p sigterm1297 --collect-only "$(treetest $part)") || rc=$?
    else
      DRV=$TESTS/drive_t1297_${LABEL}_${part}_collect.py; cp $DRIVER $DRV
      (cd $R/tmp && T1297_ROOT=$R/tmp/collect T1297_DEADLINE=0 T1297_PLAN=$part $PYT -q --collect-only "$DRV" -k test_t1297) || rc=$?
      rm -f $DRV
    fi
  done
  exit $rc
fi
grep -q '^# READY1297' $DRIVER 2>/dev/null || { echo "T1297_INPUT the driver is not ready"; exit 3; }

mkdir -p $O/home $R/tmp; cd $O || exit 3
[ ! -e $O/stopped ] || mv -f $O/stopped $O/stopped.old
export T1297_COMMIT=$want
export HOME=$O/home T1297_DEADLINE=$((START + BUDGET - 40)) T1297_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" plan "$PLAN" job "$T1297_JOB" cache "$TT_DIT_CACHE_DIR" server "${SERVER:-none}" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"

first=1
for part in $PARTS; do
  [ ! -e $O/$part.done ] || { echo "T1297 $LABEL $part: passed in an earlier job"; continue; }
  left=$((START + BUDGET - $(date +%s)))
  # planning only: a second part of one job starts when the clock has room for one model load and its renders
  [ $first = 1 ] || [ $left -ge 240 ] || { echo "T1297 $LABEL $part: not started, the job's clock is short" | tee $O/stopped; exit 7; }
  first=0
  echo "T1297 $LABEL $part: starts"
  if [ $PLAN = tree ]; then
    timeout --foreground -k 10 $((left - 5)) $PYT -sv -p sigterm1297 "$(treetest $part)" 2>&1 | tee run.last.log | tee -a run.log
    prc=${PIPESTATUS[0]}
  else
    DRV=$TESTS/drive_t1297_${LABEL}_${part}_job.py; cp $DRIVER $DRV
    T1297_PLAN=$part timeout --foreground -k 10 $((left - 5)) $PYT -sv --timeout=$((left - 15)) "$DRV" -k test_t1297 2>&1 | tee run.last.log | tee -a run.log
    prc=${PIPESTATUS[0]}
  fi
  if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
    [ $PLAN != tree ] || echo "the test passed in job $T1297_JOB" > $O/$part.done
    [ -e $O/$part.done ] || { echo "T1297 $LABEL $part: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null))"; exit 7; }
    echo "T1297 $LABEL $part: ok"
    continue
  fi
  case $prc in 124|130|143) echo "T1297 $LABEL $part: stopped by the clock or a signal (rc=$prc)"; exit 7 ;; esac
  if grep -qE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -qE '^=+ 1 failed' run.last.log \
      && ! grep -qE '^=+ .*error' run.last.log; then
    echo "T1297 $LABEL $part: cut by the test's own timeout"; exit 7
  fi
  echo "T1297_PYTEST_FAIL $LABEL $part rc=$prc"; exit 6
done
echo "T1297 $LABEL: ok"
exit 0
