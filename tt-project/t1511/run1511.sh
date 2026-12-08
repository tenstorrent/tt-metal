#!/bin/bash
# run1511.sh: task 1511's cut-down copy of t1488/run1488.sh. One blx04 broker job: the Flash pipeline renders ONE clip
# with the keys the port is served with, and the driver's dump hook saves the real Q, K, V (and the output) of the
# dense ring attention op of that clip under /home/smarton/fasth3/data/t1511/dump (see drive_flash1511.py).
# The python side is this task's tree copy of the commit (prep1511.sh), laid over task 1442's build
# (worktrees/t1442-build). Read-only inputs stay task 1444's (/home/smarton/fasth3/data/t1444: the weight cache
# dit_cache and the pictures); everything this job writes goes under /home/smarton/fasth3/data/t1511 (clips, tmp,
# dump and its own copy of the kernel cache, jit).
# run1511.sh <commit> <label> <budget s, at most 570>|check <plan> [-]
#   label  flashon*: Flash, the served keys alone (MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_LOWRES_STEPS=0
#          H3_SOL_ATTN=0); the 77824 rung and the block-table floor are the tree's default (ON). No other arm here.
#   plan   one Flash clip token, e.g. ex4s-n243-f6-e-s44 (the hedgehog, 243 frames = 10 s, 6 forwards, first + last
#          picture, seed 44). The request is 1344x768.
# The dump hook's switches are set here and nowhere else: T1511_DUMP_DIR, T1511_DUMP_FORWARDS (1,4),
# T1511_DUMP_BLOCKS (first,mid,last), T1511_DUMP_HEADS (2), T1511_REF (the same clip of task 1488, read only).
# T1205_COLLECT=1: CPU only, pytest --collect-only of the driver and its plan; no device is opened.
# Host load (uptime) is printed at the start and the end of the job and kept in <out>/load.txt.
# exit: 0 the clip and every dump are kept, 7 stopped by the clock or a signal (resumable), 6 the test failed,
# 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1444; Q=/home/smarton/fasth3/data/t1511
B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null); JIT=$Q/jit
[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] || { echo "T1205_INPUT task 1442's build is not finished clean"; exit 3; }
W=$Q/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1205_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1205_INPUT no tree copy of $SHA at $W (prep1511.sh makes it)"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1205_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1205_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset T1488_VSA T1488_LADDER T1205_LIGHTX2V T1205_ADAPTER T1205_FIRST T1205_OPT
unset T1511_DUMP_DIR T1511_DUMP_FORWARDS T1511_DUMP_BLOCKS T1511_DUMP_HEADS T1511_DUMP_MAX_MB T1511_DUMP_TOTAL_MB T1511_DUMP_OUT T1511_DUMP_MIN_LEFT T1511_REF
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_SOL_POOLED \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_TABLE_FLOOR MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_ALLOW_DOWNLOAD
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash
case $LABEL in
flashon*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 ;;
*) echo "T1205_INPUT unknown label $LABEL (task 1511 has the flashon arm only)"; exit 2 ;;
esac
echo "$PLAN" | grep -qE '^(ex4|mo|cam)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44)$' || { echo "T1205_INPUT plan $PLAN: one Flash clip token is wanted"; exit 2; }
[ -z "$OPT" ] || { echo "T1205_INPUT no optional plan in task 1511"; exit 2; }
DRIVER=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1511/tt-project/t1511/drive_flash1511.py
export T1511_DUMP_DIR=$Q/dump$(case $PLAN in *-n362-*) echo 15;; esac) T1511_DUMP_FORWARDS=1,4 T1511_DUMP_BLOCKS=first,mid,last T1511_DUMP_HEADS=2
export T1511_REF=/home/smarton/fasth3/data/t1488/out/flashon10c/results.jsonl
E=$TT_DIT_CACHE_DIR/minimax-h3
F=$MINIMAX_H3_FLASH_PATH/fl2va_bf16
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
LEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
O=$Q/out/$LABEL
export T1205_ROOT=$O T1205_LABEL=$LABEL T1205_CASES=$Q/cases.json T1205_FRAME=$R/frames/ex4-first.png T1205_END=$R/frames/ex4-last.png T1205_PLAN=$PLAN
for f in $DRIVER $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/text_encoder \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $ENC \
  $T1205_CASES $T1205_FRAME $T1205_END $TT_METAL_CACHE $Q/jit.copied $Q/tmp $T1511_DUMP_DIR; do
  [ -e "$f" ] || { echo "T1205_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1205_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ -e "$T1511_REF" ] || echo "T1205 note: no reference row at $T1511_REF; the clip's hashes are kept without a comparison"
SW="$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|PROMPT|DYNAMIC)|H3_VAE_DECODER|LTX_TRACED|T1511_)' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1205 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, flash leaf $DIG, load switches $SW"; exit 0; }
if [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $Q/tmp && T1205_ROOT=$Q/tmp/collect T1205_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  (cd $Q/tmp && T1205_ROOT=$Q/tmp/collect T1205_DEADLINE=0 python - "$DRV" <<'PY'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("drv", sys.argv[1]); d = importlib.util.module_from_spec(spec); spec.loader.exec_module(d)
todo = d._plan()
assert len(todo) == 1, todo
print(f"T1205 collect: {[(c['name'], c['frames'], c['forwards'], c['mode'], c['seed']) for c in todo]}; dump dir {d.DUMP}, forwards {d.DUMP_FORWARDS}, blocks {d.DUMP_BLOCKS}, heads {d.DUMP_HEADS}; reference {d._reference(todo[0]['token'])}")
PY
  ) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1205' $DRIVER 2>/dev/null || { echo "T1205_INPUT the driver $DRIVER is not ready"; exit 3; }
mkdir -p $O/home $Q/tmp; cd $O || exit 3
export T1205_SHA=$want
export HOME=$O/home T1205_DEADLINE=$((START + BUDGET - 40)) T1205_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
load() { echo "T1205 load $1: $(uptime | sed 's/^ *//')"; echo "$T1205_JOB $1 $(date +%s) $(cut -d' ' -f1-3 /proc/loadavg)" >> $O/load.txt; }
load start
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$((START + BUDGET - $(date +%s)))" job "$T1205_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" load_switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_job.py
cp $DRIVER $DRV
rc=0
left=$((START + BUDGET - $(date +%s)))
if [ $left -lt 250 ]; then
  echo "T1205 $LABEL: $left s left before the clip ($PLAN): resumable"; rc=7
else
  rm -f $O/stopped $O/done
  echo "T1205 clip: plan $PLAN, $left s left"
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t1205 2>&1 | tee run.last.log | tee -a run.log
  prc=${PIPESTATUS[0]}
  if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
    [ -e $O/done ] || { echo "T1205 $LABEL: the test passed but the clip or its dumps are not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; rc=7; }
  elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
    echo "T1205 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; rc=7
  elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
    echo "T1205 $LABEL: cut by the test's own timeout (rc $prc): resumable"; rc=7
  else
    echo "T1205_PYTEST_FAIL $LABEL rc=$prc"; rc=6
  fi
fi
rm -f $DRV
load end
[ $rc != 0 ] || echo "T1205 $LABEL: ok, dumps in $T1511_DUMP_DIR ($(ls $T1511_DUMP_DIR 2>/dev/null | tr '\n' ' '))"
exit $rc
