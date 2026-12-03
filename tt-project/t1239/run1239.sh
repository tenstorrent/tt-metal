#!/bin/bash
# run1239.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1239 (task #1187's run1187.sh with this task's folders and the arm s3.de): one model load, then the plan's clips (drive_t1239.py: tokens
# ex4s-10-f49-<arm>-s<seed>), each kept as lossless yuv420p frames + waveform (export: post1239.py).
# The weights are always SulphurAI's Sulphur 3 as published: /home/smarton/models/sulphur-3/s3.safetensors through
# the tree's single-file loader (H3_TRANSFORMER_FILE, layout comfy_pruned); text encoder and VAEs are base H3's.
#   label   load-time settings (RULE.txt's arms; a label's clips go to out/<label> and carry the arm of the same name)
#   s3      none: the tree's defaults for the file (arm a)
#   s3.b    the four matmul defaults off, as the tree's own off path builds them: MINIMAX_H3_AGMM_MODE=accurate and the
#           to_qkv, FF up and ring attention matmuls at hifi2 (policy.PRUNED_SPEED_DEFAULTS_OFF gives exactly these)
#   s3.bs / s3.bp / s3.bv   s3.b and MINIMAX_H3_STEP_CACHE=0 / MINIMAX_H3_ADALN_PRECOMPUTE=0 / H3_VAE_DECODER_MM_FIDELITY=HiFi4
#   s3.d    all seven off as blx04 job 142 was loaded: accurate, the three matmuls at hifi4, step cache off, AdaLN
#           precompute off, VAE decoder matmuls HiFi4. Its clips run arm d, which adds H3_SOL_ATTN=0 and
#           MINIMAX_H3_LOWRES_STEPS=0 on the request.
#   s3.t    none, on the landing head's tree copy: the default path after the change (arm t)
#   s3.de   s3.d and H3_VAE_ENCODER_BF16=1: the bfloat16 start-frame encode job 142 ran (task #1239's arm A). Its
#           clips run arm de (the request switches of arm d).
# No Sol, low-res, step-cache, fidelity or prompt-reuse switch is set at load but the ones the label names
# (T1187_LOAD_KEYS tells the driver which request switches the load holds). Set here for every arm alike:
# MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
# The converted transformer leaf is our own: the job that misses it converts and writes it (the tree's own load
# path), then stops by its clock (exit 7) and the next one renders.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1239; D=$P/t1239
W=$R/tree-${SHA:0:12}
# The tree copy runs on the build worktree its BUILD.wt names (prep1187.sh; its build commit: COMMIT.build beside this
# script), with the kernel cache jit-tip.
B=$(cat $W/BUILD.wt 2>/dev/null); BUILD=$(cat $D/COMMIT.build 2>/dev/null); JIT=$R/jit-tip
[ -n "$BUILD" ] && [ -n "$B" ] && [ -d "$B" ] || { echo "T1187_INPUT no recorded build for the tree copy $W"; exit 3; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1187_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1187_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1187_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1187_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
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
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
S3=/home/smarton/models/sulphur-3/s3.safetensors
export T1187_ADAPTER=
MODEL=${LABEL%%.*}; VARIANT=; [ "$MODEL" = "$LABEL" ] || VARIANT=${LABEL#*.}
[ "$MODEL" = s3 ] || { echo "T1187_INPUT unknown label $LABEL"; exit 2; }
export H3_TRANSFORMER_FILE=$S3 H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=comfy_pruned_s3_$(stat -Lc %s $S3 2>/dev/null)_resident_adaln
OWN=1  # the leaf is our own: converted and written by the first job that misses it
export T1187_OWN_LEAF=$OWN T1187_LOAD_KEYS=
four() { export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 \
    MINIMAX_H3_SDPA_MM_FIDELITY=hifi2; T1187_LOAD_KEYS="MINIMAX_H3_SDPA_MM_FIDELITY"; }
case $VARIANT in
''|t) ;;
b) four ;;
bs) four; export MINIMAX_H3_STEP_CACHE=0; T1187_LOAD_KEYS="$T1187_LOAD_KEYS MINIMAX_H3_STEP_CACHE" ;;
bp) four; export MINIMAX_H3_ADALN_PRECOMPUTE=0; T1187_LOAD_KEYS="$T1187_LOAD_KEYS MINIMAX_H3_ADALN_PRECOMPUTE" ;;
bv) four; export H3_VAE_DECODER_MM_FIDELITY=HiFi4 ;;
# b with the matmul fidelities at HiFi4 as arm d has them: all three (bh), or one alone (bq, bf, bx)
bh) four; export MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 ;;
bq) four; export MINIMAX_H3_QKV_MM_FIDELITY=hifi4 ;;
bf) four; export MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 ;;
bx) four; export MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 ;;
d) export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 \
    MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_DECODER_MM_FIDELITY=HiFi4
  T1187_LOAD_KEYS="MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_STEP_CACHE MINIMAX_H3_ADALN_PRECOMPUTE" ;;
de) export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 \
    MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_DECODER_MM_FIDELITY=HiFi4 H3_VAE_ENCODER_BF16=1
  T1187_LOAD_KEYS="MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_STEP_CACHE MINIMAX_H3_ADALN_PRECOMPUTE" ;;
lm) export MINIMAX_H3_DYNAMIC_LENGTH=1 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 \
    MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_ENCODER_BF16=1
  # arm M of task #1239: the tip set like tt-metal main (the lm list of t1200/runo1200.sh); the VAE decoder fidelity stays at its default
  T1187_LOAD_KEYS="MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_STEP_CACHE MINIMAX_H3_ADALN_PRECOMPUTE" ;;
*) echo "T1187_INPUT unknown variant $VARIANT of $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAFDIR=$E/$LEAF; LEAF=$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
NEED=$LEAF; [ -z "$OWN" ] || NEED=
O=$R/out/$LABEL
export T1187_ROOT=$O T1187_LABEL=$LABEL T1187_CASES=$R/cases.json T1187_FRAME=$R/frames/ex4-first.png T1187_PLAN=$PLAN T1187_OPT=$OPT
for f in $H3_TRANSFORMER_FILE $T1187_ADAPTER $NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1187_CASES $T1187_FRAME $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1187_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1187_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1187 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1187_ADAPTER:-none}, file ${H3_TRANSFORMER_FILE:-none}, model folder $MINIMAX_H3_MODEL_PATH, transformer leaf $([ -e $LEAF ] && echo converted || echo 'not converted yet: this job converts and writes it'), load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN)|H3_VAE_(DE|EN)CODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1239.py
if [ "${T1187_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1239_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1187_ROOT=$R/tmp/collect T1187_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1187) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1187' $DRIVER 2>/dev/null || { echo "T1187_INPUT the driver $DRIVER is not ready"; exit 3; }
# a killed build of ours leaves only its hidden staging folder, inside our own leaf folder: removed before the next build
[ -z "$OWN" ] || [ -e $LEAF ] || for s in $LEAFDIR/.*.staging-*; do [ ! -d "$s" ] || rm -rf "$s"; done
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1187_COMMIT=$want
export HOME=$O/home T1187_DEADLINE=$((START + BUDGET - 30)) T1187_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1187_JOB" cache "$TT_DIT_CACHE_DIR" model_path "$MINIMAX_H3_MODEL_PATH" file "${H3_TRANSFORMER_FILE:-}" leaf "$([ -e $LEAF ] && echo converted || echo missing)" plan "$PLAN" opt "$OPT" adapter "$T1187_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_(DE|EN)CODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1239_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1187 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1187 $LABEL: ok"; exit 0; fi
  echo "T1187 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1187 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1187_PYTEST_FAIL $LABEL rc=$prc"; exit 6
