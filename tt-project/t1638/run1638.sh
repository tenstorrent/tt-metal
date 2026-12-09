#!/bin/bash
# run1638.sh: TASK 1638 COPY of t1623/run1623c.sh (changes: Q8 for the output folder; only the fp32-arm labels
# flashofp32refpops and flashofp32refpopsNN, which unset MINIMAX_H3_SDPA_MM_FIDELITY and set T1608_SDPA_FP32=1 as
# run1623b.sh did for its fp32 labels; the driver stays t1623/drive_ops1623.py, unchanged; 30 s, not 10, between the
# stop signal and the kill, so the driver can close the device). Below: 1623c's.
# run1623c.sh: TASK 1623 Step C COPY of run1623b.sh (changes: the driver drive_ops1623.py, only the base-arm label
# flashorefpops, T1623_OPS = the inside list: input and output of each op of the attention half of those blocks; the run
# ends after the last of them; the label's own blocks folder is emptied first). Below: 1623b's.
# run1623b.sh: TASK 1623 COPY of t1608/run1608.sh (changes: D, Q8, the driver drive_blocks1623.py, and a label with
# fp32ff also sets T1623_FF_FP32=1: fp32 accumulation forced on the matmul-family calls that have it off). Below: 1608's.
# run1608.sh: TASK 1608 COPY of t1577/run1577.sh (changes: D, Q8 for the output folder, the driver drive_blocks1608.py, and
# an fp32 label unsets MINIMAX_H3_SDPA_MM_FIDELITY and sets T1608_SDPA_FP32=1; tree, build, jit and inputs are task 1577's).
# Below, task 1577's own text: task 1577's blx04 broker job for the per-block read of forward 0 (HyperFlow Flash, the 4 s hedgehog ex4
# request, 107 frames, 1344x768, seed 42, 6 forwards). Made from t1517/run1517.sh and t1560/run1560.sh: the python side of
# <commit> (a tree copy by prep1577.sh under /home/smarton/fasth3/data/t1577) laid over the shared build of fasth3-build
# (/home/smarton/fasth3/data/builds/f1d42f712847, the key of ltx-rt head 632e733c6260). Read-only inputs: task 1444's
# weight cache (dit_cache), task 1445's prompt file and start picture, task 1517's prompt rows of the CPU run. Everything
# this task writes goes under /home/smarton/fasth3/data/t1577 (dev/<label>, tmp, its own copy of the kernel cache, jit).
# Driver: t1577/drive_blocks1577.py (one request, stopped after forward 0; no clip, no decode, no timing).
# run1577.sh <commit> <label> <budget s, at most 550>|check <inside: auto|none|block list> [<force NN:file>|-]
# The arm is the label; every arm has MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0.
#   flasho*  arm O of task 1517: every accuracy switch the port has set, every speed default off
#   flashs*  as served: the keys above alone
# A label with refp gives the driver the CPU run's prompt rows in place of the device encode's (task 1517's file).
# exit: 0 the dump is complete, 7 stopped by the clock or a signal (resumable into the same folder), 6 the test failed,
# 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-550}; INSIDE=${4:?inside}; FORCE=${5:-}; [ "$FORCE" != - ] || FORCE=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; Q=/home/smarton/fasth3/data/t1577; D=$P/t1623; Q8=/home/smarton/fasth3/data/t1638
R=/home/smarton/fasth3/data/t1445; C=/home/smarton/fasth3/data/t1444/dit_cache; R17=/home/smarton/fasth3/data/t1517
B=/home/smarton/fasth3/data/builds/f1d42f712847; BUILD=$(git -C $B rev-parse HEAD 2>/dev/null); JIT=$Q/jit
[ -e $B/.fh-build-ok ] || { echo "T1577_INPUT the shared build $B is not finished (no .fh-build-ok)"; exit 3; }
W=$Q/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 550 ] || { echo "T1577_INPUT budget $BUDGET over 550"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1577_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1577_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1577_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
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
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_ALLOW_DOWNLOAD T1577_FORCE T1577_INSIDE T1577_COMPOSER_CHECK T1517_REF_PROMPT
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$C MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash
case $LABEL in
flasho*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 \
  MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 \
  H3_VAE_DECODER_MM_FIDELITY=hifi4 MINIMAX_H3_PROMPT_REUSE=0 ;;
flashs*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 ;;
*) echo "T1577_INPUT unknown label $LABEL"; exit 2 ;;
esac
# task 1608: the fp32 arm. The op's fp32 path is its non-streaming path and refuses a matmul fidelity.
unset T1608_SDPA_FP32 T1623_FF_FP32
unset T1623_OPS
case $LABEL in
flashofp32refpops|flashofp32refpops[0-9][0-9]) unset MINIMAX_H3_SDPA_MM_FIDELITY; export T1608_SDPA_FP32=1 ;;
*) echo "T1577_INPUT run1638.sh runs only the labels flashofp32refpops and flashofp32refpopsNN (fp32 arm, ops dump)"; exit 2 ;;
esac
echo "$INSIDE" | grep -qE '^[0-9]+(,[0-9]+)*$' || { echo "T1577_INPUT inside $INSIDE: the ops dump needs a block list"; exit 2; }
export T1623_OPS=$INSIDE
case $LABEL in *refp*) export T1517_REF_PROMPT=$R17/in/ref-prompt-s42.npz; [ -s $T1517_REF_PROMPT ] || { echo "T1577_INPUT missing $T1517_REF_PROMPT"; exit 3; } ;; esac
case $INSIDE in auto|none) ;; *) echo "$INSIDE" | grep -qE '^[0-9]+(,[0-9]+)*$' || { echo "T1577_INPUT inside $INSIDE: auto, none or a block list"; exit 2; } ;; esac
export T1577_INSIDE=$INSIDE
if [ -n "$FORCE" ]; then
  echo "$FORCE" | grep -qE '^[0-9]+:/' && [ -s "${FORCE#*:}" ] || { echo "T1577_INPUT force $FORCE: NN:<file that exists>"; exit 3; }
  export T1577_FORCE=$FORCE
fi
DRIVER=$D/drive_ops1623.py
E=$TT_DIT_CACHE_DIR/minimax-h3
F=$MINIMAX_H3_FLASH_PATH/fl2va_bf16
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
LEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
O=$Q8/dev/$LABEL
export T1577_OUT=$O T1577_CASES=$R/cases.json T1577_FRAME=$R/frames/ex4-first.png
for f in $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/text_encoder \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $ENC $T1577_CASES $T1577_FRAME $TT_METAL_CACHE $Q/jit.copied; do
  [ -e "$f" ] || { echo "T1577_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1577_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SW="$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|PROMPT|DYNAMIC)|H3_VAE_DECODER|LTX_TRACED|T1577_(INSIDE|FORCE)|T1517_REF_PROMPT|T1608_|T1623_)' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1577 check ok: $LABEL on $SHA, build $BUILD, inside $INSIDE, force ${FORCE:-none}, flash leaf $DIG, load switches $SW"; exit 0; }
if [ "${T1577_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1577_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (mkdir -p $Q/tmp && cd $Q/tmp && T1577_OUT=$Q/tmp/collect T1577_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1577) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1577' $DRIVER 2>/dev/null || { echo "T1577_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $Q/tmp; cd $O || exit 3
rm -f $O/stopped
rm -rf $O/blocks
export T1577_SHA=$want
export HOME=$O/home T1577_DEADLINE=$((START + BUDGET - 40)) T1577_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1577_JOB" cache "$TT_DIT_CACHE_DIR" inside "$INSIDE" force "$FORCE" load_switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1577_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 30 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 25)) "$DRV" -k test_t1577 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
complete=$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("complete"))' $O/blocks/meta.json 2>/dev/null)
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ "$complete" = True ] && [ ! -e $O/stopped ]; then echo "T1577 $LABEL: ok, the dump is complete"; exit 0; fi
  echo "T1577 $LABEL: the test passed but the dump is not complete ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1577 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1577 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1577_PYTEST_FAIL $LABEL rc=$prc"; exit 6
