#!/bin/bash
# run1524.sh <job: j1 | j2 | j3> <budget seconds | check>
# One device broker job of task 1524 (where frame 0 loses luma against the start picture): one model load, then the
# job's arms in priority order (drive_t1524.py), each kept as rows, anchors and raw yuv420 frames in $R/<arm>/.
#   j1  LightX2V fl2v v1.3 on transformer (task t2va):        lx-fl, lx-f
#   j2  LightX2V ref2v v1.0 on transformer_ref (task ref2va): lxr-rfl, lxr-fl, lxr-rf
#   j3  HyperFlow 8 step v1.0 on transformer_ref, sharded weights (MINIMAX_H3_DIT_FSDP=1, as serving's mode
#       h3-hyperflow-r2v): hfr-rfl, hfr-fl
# Base MiniMax H3 only. Tree: origin/ltx-rt's head $SHA (a git archive, prep1524.sh); build: the worktree t1140-land,
# whose ttnn and tt_metal sources equal that commit's. Weights and kernel caches are staged by prep1524.sh.
# Switches as serving sets them for adapters: MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0, MINIMAX_H3_DYNAMIC_LENGTH=0,
# LTX_TRACED=1; as task 1124: MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway), MINIMAX_H3_PROMPT_REUSE=0.
# An arm whose arm.json exists is skipped, so a job cut by a signal or the clock goes on where it stopped.
# Exit: 0 the driver ended on its own with the first arm kept (arms skipped for time are in job-<job>/arms.jsonl);
#       7 stopped by a signal or the clock (resumable); 6 the test failed; 3 an input is missing; 2 a wrong argument.
# CPU only: `run1524.sh <job> check` (inputs), `T1524_COLLECT=1 run1524.sh <job> 570` (imports and names, no device).
set -o pipefail
JOB=${1:?job}; BUDGET=${2:-570}
SHA=bb3645e89ac9773ff63a0e497a75f1374f98d0e2
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1524; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); W=$R/tree-${SHA:0:12}; DRIVER=$D/drive_t1524.py
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1524_INPUT task 1140's build is not finished clean"; exit 3; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1524_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1524_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1524_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' ||
  { echo "T1524_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
for v in $(env | sed -n -E 's/^((H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*)=.*/\1/p') CI SLURM_JOB_ID LTX_TRACED; do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_PROMPT_REUSE=0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
A=/home/smarton/models/lightx2v-h3-turbo; E=$TT_DIT_CACHE_DIR/minimax-h3; L=TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
case $JOB in
j1) PART=transformer; ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  LEAF=$E/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0/$L ;;
j2) PART=transformer_ref; ADAPTER=$A/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
  LEAF=$E/transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0/$L ;;
j3) PART=transformer_ref; ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors; export MINIMAX_H3_DIT_FSDP=1
  LEAF=$E/transformer_ref_resident_adaln_fsdp_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/$L ;;
*) echo "T1524_INPUT unknown job $JOB"; exit 2 ;;
esac
X=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4; M=$MINIMAX_H3_MODEL_PATH; O=$R/job-$JOB
for f in $ADAPTER $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $M/$PART $M/text_encoder $M/vae $M/audio_vae \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162 \
  $X/first.jpg $X/last.jpg $X/sheet.jpg $X/prompt.txt $DRIVER $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1524_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1524_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
grep -q '^# READY1524' $DRIVER 2>/dev/null || { echo "T1524_INPUT the driver $DRIVER is not ready"; exit 3; }
export T1524_ROOT=$R T1524_JOB=$JOB T1524_SHA=$want
SW=$(env | grep -E '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_)' | sort | tr '\n' ' ')
[ "$BUDGET" != check ] || { echo "T1524 check ok: $JOB on $SHA, build $BUILD, adapter $ADAPTER, switches $SW"; exit 0; }
mkdir -p $O/home $R/tmp
if [ "${T1524_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1524_${JOB}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1524_ROOT=$R/tmp/collect T1524_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1524) || rc=$?
  exit $rc  # the driver copy stays in the data tree; the next run writes over it
fi
left=$((START + BUDGET - $(date +%s)))
cd $O || exit 3
export HOME=$O/home T1524_DEADLINE=$((START + BUDGET - 40)) T1524_BROKER_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' JOB "$JOB" SHA "$SHA" left "$left" broker_job "$T1524_BROKER_JOB" cache "$TT_DIT_CACHE_DIR" adapter "$ADAPTER" switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1524_${JOB}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1524 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
: # the driver copy stays in the data tree; the next job writes over it
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1524 $JOB: ok $(tr -d '\n' < $O/done)"; exit 0; fi
  echo "T1524 $JOB: the test passed but the job is not done ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1524 $JOB: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1524 $JOB: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1524_PYTEST_FAIL $JOB rc=$prc"; exit 6
