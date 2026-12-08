#!/bin/bash
# run1492.sh: task 1492's copy of t1456/run1456.sh for the timing arms of HyperFlow Flash on the port's head, laid over
# task 1442's build (worktrees/t1442-build). Read-only inputs stay task 1444's (/home/smarton/fasth3/data/t1444: the
# weight cache dit_cache and the pictures); everything this task writes goes under /home/smarton/fasth3/data/t1492 (tree
# copy, clips, tmp and its own copy of the kernel cache, jit). Driver: t1492/drive_flash1492.py.
# run1492.sh <commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job: one model load, then the plan's clips. The arm is the label (SETTINGS-port-1492.txt):
#   flashd*   arm D, dense: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
#   flashp3*  arm P3: arm P with H3_SOL_DENSE_STEPS=3
#   flashp*   arm P, sparse (Sol-Attn): arm D with H3_SOL_ATTN=1
#   flashx*   arm X, the author's length mode, dense: MINIMAX_H3_DYNAMIC_LENGTH=1, LTX_TRACED unset
#   flashv*   arm V, the author's mechanism: arm X with vsa_config=MiniMaxH3VSAConfig(sparsity=0.9) (T1492_VSA=0.9)
#   flashld*  arm LD: arm D with the 10 s cells' own padded lengths as extra rungs (T1492_LADDER=73728,75776,77824)
#   flashlp*  arm LP: arm P with the same extra rungs
#   flashlv*  arm LV: arm LD with the author's mechanism on the traced path (T1492_VSA=0.9)
#   flashlt*  arm LT: arm D with the author's mechanism (T1492_VSA=0.9) and a rung every 512 rows (T1492_LADDER=fit512),
#             so each cell pads to the shortest length its VSA tiles fit, as the author's branch does
#   flashbd*  arm BD: arm D (the ladder as served) with MINIMAX_H3_AGMM_TABLE_FLOOR=1; runs on the scratch commit too
#   flashlb*  arm LB: arm LF with MINIMAX_H3_AGMM_TABLE_FLOOR=1 (the fused-matmul block table off M_block 2 at 13 and
#             26 M-tiles a core); runs only on a tree copy that has the switch (scratch commit a918af9bf47e)
#   flashlf*  arm LF: arm D with a rung every 512 rows (T1492_LADDER=fit512): the dense port at the author's padded
#             lengths at every clip length (at 10 s the same three lengths as arm LD)
#   flashbv*  arm BV: arm D with the author's mechanism on the traced path (T1492_VSA=0.9), the ladder as it is
# Set for every clip alike: MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway). Host load (uptime) is
# printed at the start and the end of the job and kept in <out>/load.txt.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1444; Q=/home/smarton/fasth3/data/t1492; D=$P/t1492
B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null); JIT=$Q/jit
[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] || { echo "T1205_INPUT task 1442's build is not finished clean"; exit 3; }
W=$Q/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1205_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1205_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1205_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1205_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_ALLOW_DOWNLOAD
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash
case $LABEL in
flashd*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 ;;
flashp3*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=3 ;;
flashp*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=1 ;;
flashx*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_DYNAMIC_LENGTH=1; unset LTX_TRACED ;;
flashv*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_DYNAMIC_LENGTH=1 T1492_VSA=0.9; unset LTX_TRACED ;;
flashld*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1492_LADDER=${T1492_RUNGS:-73728,75776,77824} ;;
flashlp*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=1 T1492_LADDER=${T1492_RUNGS:-73728,75776,77824} ;;
flashlv*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1492_VSA=0.9 T1492_LADDER=${T1492_RUNGS:-73728,75776,77824} ;;
flashlt*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1492_VSA=0.9 T1492_LADDER=fit512 ;;
flashlf*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1492_LADDER=fit512 ;;
flashlb*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1492_LADDER=fit512 MINIMAX_H3_AGMM_TABLE_FLOOR=1 ;;
flashbd*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_TABLE_FLOOR=1 ;;
flashbv*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1492_VSA=0.9 ;;
*) echo "T1205_INPUT unknown label $LABEL"; exit 2 ;;
esac
# A VSA build loads the '_vsa' transformer leaf (the plain leaf plus zero gate weights, made on CPU by mkvsa1492.py).
# It lives in this task's folder beside links to the other leaves, so nothing is written into task 1444's cache.
[ -z "${T1492_VSA:-}" ] || export TT_DIT_CACHE_DIR=$Q/dit_cache
unset T1205_FIRST  # every job builds Flash
DRIVER=$P/t1492/drive_flash1492.py
export T1205_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
F=$MINIMAX_H3_FLASH_PATH/fl2va_bf16
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
LEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
HLEAF=$E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
VLEAF=; [ -z "${T1492_VSA:-}" ] || VLEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_${DIG}_vsa/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$Q/out/$LABEL
export T1205_ROOT=$O T1205_LABEL=$LABEL T1205_CASES=$Q/cases.json T1205_FRAME=$R/frames/ex4-first.png T1205_END=$R/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT=$OPT
for f in $T1205_ADAPTER $LEAF $VLEAF $HLEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/text_encoder \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $ENC \
  $T1205_CASES $T1205_FRAME $T1205_END $TT_METAL_CACHE $Q/jit.copied; do
  [ -e "$f" ] || { echo "T1205_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1205_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SW="$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|PROMPT|DYNAMIC)|H3_VAE_DECODER|LTX_TRACED|T1492_VSA|T1492_LADDER)' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1205 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, flash leaf $DIG, load switches $SW"; exit 0; }
if [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $Q/tmp && T1205_ROOT=$Q/tmp/collect T1205_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1205' $DRIVER 2>/dev/null || { echo "T1205_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $Q/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1205_SHA=$want
export HOME=$O/home T1205_DEADLINE=$((START + BUDGET - 40)) T1205_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
load() { echo "T1205 load $1: $(uptime | sed 's/^ *//')"; echo "$T1205_JOB $1 $(date +%s) $(cut -d' ' -f1-3 /proc/loadavg)" >> $O/load.txt; }
load start
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1205_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" load_switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1205 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
load end
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1205 $LABEL: ok"; exit 0; fi
  echo "T1205 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1205 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1205 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1205_PYTEST_FAIL $LABEL rc=$prc"; exit 6
