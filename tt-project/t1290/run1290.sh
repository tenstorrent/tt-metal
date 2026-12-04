#!/bin/bash
# run1290.sh <label> <budget s, at most 570>|check <start>[,keyerror|,repotest|,both] <tree sha12>
# One blx04 broker job of task #1290 (user order, message id 3004): serving's fast ErosMax/Mystic switch on a tree
# of ltx-rt (drive_t1290.py). One fresh load of the start model, renders, serving's own hotswap.h3_dit_swap
# (ltx-server 9c22d25fa, a read-only copy under the data folder) to the other model, renders, the switch back,
# renders, one plain text-only pipeline call. Same clip and noise every time, kept as lossless yuv420p frames.
# A structure copy of task #1253's run1253.sh (same build worktree t1140-land; the tree is a python copy of the
# commit under the data folder, which changes no C++; the kernel cache is a copy of task 1253's).
#   label   the output folder under out/
#   start   v1t      the low-step ErosMax file /home/sulphur/models/v1/v1t.safetensors
#           v1tm025  the Mystic fuse serving runs, /home/sulphur/models/v1/v1tm025.safetensors
#   ,keyerror  the first render after the switch must raise KeyError (the reproduction on the base head); its
#           trace is kept in keyerror.txt and the job ends there.
#   ,repotest  not the driver: the tree's own device test of the switch, test_transformer_switch_minimax_h3.py::
#           test_transformer_file_switch_renders_each_way, with MINIMAX_H3_SWITCH_FILES naming the two files and
#           the plugin sigterm1290.py (a clean end on the job's clock; cached weights load as a hit or it fails).
#   ,both   one job for the head to be pushed: the tree's own device test first (as ,repotest; its log is
#           repotest.last.log, its pass repotest.done), then the driver from <start>. The job is ok only when both are.
# Load switches, as serving sets them for every ErosMax and Mystic mode: H3_SOL_ATTN=0,
# MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi,
# MINIMAX_H3_SDPA_MM_FIDELITY=lofi. Per request the driver sets MINIMAX_H3_SAMPLER=euler and, for the Mystic
# 8-forward start-picture clip, H3_SOL_DENSE_JOB=1, as serving does. One pass only: no two-pass keys.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal, 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?start}; TREE=${4:?tree sha12}
STEM=${PLAN%%,*}; EXPECT=; [ "$PLAN" = "$STEM" ] || EXPECT=${PLAN#*,}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1290; D=$P/t1290
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1290_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-$TREE
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1290_INPUT budget $BUDGET over 570"; exit 2; }
SHA=$(cat $W/COMMIT 2>/dev/null); [ -n "$SHA" ] && [ "${SHA:0:12}" = "$TREE" ] || { echo "T1290_INPUT no tree copy of $TREE at $W"; exit 3; }
want=$SHA
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1290_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1290_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
SERVER=$R/ltx-server-9c22d25fa
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools:$SERVER PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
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
  MINIMAX_H3_DRAM_PROBE H3_SERVES_T2V H3_TASK
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
case $STEM in
v1t | v1tm025) ;;
*) echo "T1290_INPUT unknown start $STEM"; exit 2 ;;
esac
case $EXPECT in
'' | keyerror | repotest | both) ;;
*) echo "T1290_INPUT unknown expectation $EXPECT"; exit 2 ;;
esac
export T1290_FILE_v1t=/home/sulphur/models/v1/v1t.safetensors T1290_FILE_v1tm025=/home/sulphur/models/v1/v1tm025.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
export H3_SOL_ATTN=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
leaf() { echo $E/comfy_pruned_$1_$(stat -Lc %s /home/sulphur/models/v1/$1.safetensors 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; }
O=$R/out/$LABEL
export T1290_ROOT=$O T1290_START=$STEM T1290_EXPECT=${EXPECT/#both/} T1290_CASES=$R/cases.json T1290_PICTURE=$R/frames/ex4-first-1344x768.png
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $T1290_FILE_v1t $T1290_FILE_v1tm025 $(leaf v1t) $(leaf v1tm025) $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $SERVER/ltx_server/hotswap.py $T1290_CASES $T1290_PICTURE $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1290_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1290_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1290 check ok: $LABEL on $SHA, build $BUILD, start $STEM, expect ${EXPECT:-served}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1290.py
REPOTEST=$W/models/tt_dit/tests/models/minimax_h3/test_transformer_switch_minimax_h3.py::test_transformer_file_switch_renders_each_way
[ "$EXPECT" != repotest ] || export MINIMAX_H3_SWITCH_FILES=$T1290_FILE_v1t,$T1290_FILE_v1tm025 PYTHONPATH=$PYTHONPATH:$D
if [ "${T1290_COLLECT:-}" = 1 ] && [ "$EXPECT" = repotest ]; then  # CPU only: the test's imports and names
  (cd $R/tmp && python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider -p sigterm1290 --collect-only "$REPOTEST"); exit $?
fi
if [ "${T1290_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1290_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1290_ROOT=$R/tmp/collect T1290_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1290) || rc=$?
  exit $rc  # the driver copy stays in the data tree; the next run writes over it
fi
grep -q '^# READY1290' $DRIVER 2>/dev/null || { echo "T1290_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
for f in stopped done repotest.done; do [ ! -e $O/$f ] || mv -f $O/$f $O/$f.old; done
export T1290_COMMIT=$want
export HOME=$O/home T1290_DEADLINE=$((START + BUDGET - 40)) T1290_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1290_JOB" cache "$TT_DIT_CACHE_DIR" start "$STEM" expect "${EXPECT:-served}" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
rrc=0
if [ "$EXPECT" = both ]; then  # the tree's own test first, on a clock that leaves the driver its three renders
  (
    export MINIMAX_H3_SWITCH_FILES=$T1290_FILE_v1t,$T1290_FILE_v1tm025 PYTHONPATH=$PYTHONPATH:$D
    timeout --foreground -k 10 $((left - 240)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
      -p sigterm1290 "$REPOTEST" 2>&1 | tee repotest.last.log | tee -a run.log
    exit ${PIPESTATUS[0]}
  )
  rrc=$?
  [ $rrc != 0 ] || ! grep -qE '^=+ 1 passed' repotest.last.log || echo "the tree's switch test passed" > $O/repotest.done
  left=$((START + BUDGET - $(date +%s)))
  echo "T1290 $LABEL: the tree's switch test ended rc $rrc ($(cat $O/repotest.done 2>/dev/null || echo not passed)); $left s left for the driver"
  case $rrc in 124 | 130 | 143) echo "T1290 $LABEL: the tree's switch test was stopped by the clock or a signal (rc $rrc)"; exit 7 ;; esac
fi
fin() {  # the job's exit: the driver's, or 6 when the tree's own test of a ,both job did not pass
  [ "$EXPECT" != both ] || [ -e $O/repotest.done ] || { echo "T1290_REPOTEST_FAIL $LABEL rc=$rrc; the driver: $2 (exit $1)"; exit 6; }
  echo "$2"; exit $1
}
if [ "$EXPECT" = repotest ]; then
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    -p sigterm1290 "$REPOTEST" 2>&1 | tee run.last.log | tee -a run.log
  prc=${PIPESTATUS[0]}
  [ $prc != 0 ] || ! grep -qE '^=+ 1 passed' run.last.log || echo "the tree's switch test passed" > $O/done
else
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1290_${LABEL}_job.py
  cp $DRIVER $DRV
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t1290 2>&1 | tee run.last.log | tee -a run.log
  prc=${PIPESTATUS[0]}
fi
: # the driver copy stays in the data tree; the next job writes over it
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  [ ! -e $O/done ] || fin 0 "T1290 $LABEL: ok"
  fin 7 "T1290 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null))"
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  fin 7 "T1290 $LABEL: stopped by the clock or a signal (rc $prc)"
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  fin 7 "T1290 $LABEL: cut by the test's own timeout (rc $prc)"
fi
fin 6 "T1290_PYTEST_FAIL $LABEL rc=$prc"
