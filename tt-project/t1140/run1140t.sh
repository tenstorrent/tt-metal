#!/bin/bash
# run1140t.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1140: the device twin of the CPU reference of Sulphur 3 + LightX2V
# (/home/smarton/fasth3/data/t1140/ref-s3lx-ex4: the authors' code, 448x256, 124 frames, the hedgehog start frame,
# seed 44). drive_t1140t.py (task #1124's twin driver, copied) renders plan token ex4-s44 from the reference's saved
# noise and keeps the frames (yuv420p), the waveform, each forward's latents and the decoder rows.
#   label     weights, both with the LightX2V adapter merged at strength 1 (4 forwards, video shift 6)
#   s3f-lx.d  the published single file (H3_TRANSFORMER_FILE=s3.safetensors, layout comfy_pruned): the path landed as
#             2e90730cfb74 on ltx-rt
#   s3h-lx.d  the same weights as a regular H3 folder (/home/smarton/models/sulphur-3/h3-layout): what the reference loaded
# Variant d, as task #1124's lx.d: every speed default of ours switched back for the whole process (Sol-Attn off,
# no low-res steps, MINIMAX_H3_AGMM_MODE=accurate, QKV / FF-up / SDPA matmuls hifi4, step cache off, AdaLN precompute
# off, VAE decoder matmuls HiFi4), MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1,
# MINIMAX_H3_PROMPT_REUSE=0.
# The merged weights are a leaf of our own under dit_cache: the first job converts and writes it and stops by its clock
# (exit 7), the next one reads it and renders. The JUDGE ref step deletes both leaves.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1140; D=$P/t1140
W=$R/tree-${SHA:0:12}
[ -s $W/BUILD.wt ] || { echo "T1140T_INPUT the tree copy $W names no build worktree"; exit 3; }
B=$(cat $W/BUILD.wt); BUILD=$(cat $D/COMMIT.build 2>/dev/null); JIT=$R/jit-tip
[ -n "$BUILD" ] && [ -d "$B" ] || { echo "T1140T_INPUT no recorded build for $B"; exit 3; }
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1140T_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1140T_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1140T_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1140T_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_PROMPT_REUSE=0
export H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 \
  MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 \
  H3_VAE_DECODER_MM_FIDELITY=HiFi4
S3=/home/smarton/models/sulphur-3/s3.safetensors; S3H=/home/smarton/models/sulphur-3/h3-layout
ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
MERGED=resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
case $LABEL in
s3f-lx.d) export H3_TRANSFORMER_FILE=$S3 H3_TRANSFORMER_LAYOUT=comfy_pruned
  LEAF=comfy_pruned_s3_$(stat -Lc %s $S3 2>/dev/null)_${MERGED}_merged; SRC=$S3 ;;
s3h-lx.d) export MINIMAX_H3_MODEL_PATH=$S3H; LEAF=transformer_$MERGED; SRC=$S3H/transformer ;;
*) echo "T1140T_INPUT unknown label $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAFDIR=$E/$LEAF; LEAF=$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
TAG=$(printf %s "$LABEL" | tr '.-' '__')
O=$R/twin/$LABEL; C=/home/smarton/fasth3/data/t1124; REF=$R/ref-s3lx-ex4
export T1140T_ROOT=$O T1140T_LABEL=lx.d T1140T_NAME=$LABEL T1140T_SHA=$SHA T1140T_PLAN=$PLAN T1140T_OPT=$OPT T1140T_WRITE_LEAF=1
for f in $SRC $ADAPTER $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/text_encoder \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $C/ex4-prompt.txt $C/ex4-first-448x256.png $REF/noise-video.pt $REF/noise-audio.pt $REF/noise-condition.pt $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1140T_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1140T_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1140T check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter $ADAPTER, file ${H3_TRANSFORMER_FILE:-none}, model folder $MINIMAX_H3_MODEL_PATH, merged leaf $([ -e $LEAF ] && echo converted || echo 'not converted yet: this job converts and writes it'), switches $(env | grep -E '^(H3_|MINIMAX_H3_|LTX_TRACED)' | grep -v MODEL_PATH | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1140t.py
if [ "${T1140T_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1140t_${TAG}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1140T_ROOT=$R/tmp/collect-twin T1140T_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1140t) || rc=$?
  rm -f $DRV; exit $rc
fi
# a killed build of ours leaves only its hidden staging folder, inside our own leaf folder: removed before the next build
[ -e $LEAF ] || for s in $LEAFDIR/.*.staging-*; do [ ! -d "$s" ] || rm -rf "$s"; done
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1140T_DEADLINE=$((START + BUDGET - 40)) T1140T_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1140T_JOB" cache "$TT_DIT_CACHE_DIR" model_path "$MINIMAX_H3_MODEL_PATH" file "${H3_TRANSFORMER_FILE:-}" leaf "$([ -e $LEAF ] && echo converted || echo missing)" plan "$PLAN" opt "$OPT" adapter "$ADAPTER" \
  switches "$(env | grep -E '^(H3_|MINIMAX_H3_|LTX_TRACED)' | grep -v MODEL_PATH | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1140t_${TAG}_job.py
trap 'rm -f $DRV' EXIT
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1140t 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
SUM=$(grep -aE '^=+ .* in [0-9.]+s' run.last.log | tail -1)
if [ $prc = 0 ] && echo "$SUM" | grep -qE '(^|[^0-9])1 passed' && ! echo "$SUM" | grep -qE '[0-9]+ (failed|errors?|skipped)'; then
  if [ -e $O/done ]; then echo "T1140T $LABEL: ok"; exit 0; fi
  echo "T1140T $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
fi
# pytest's own timeout is the job's clock (the conversion job ends this way once its leaf is written): resumable
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && echo "$SUM" | grep -qE '(^|[^0-9])1 failed' && ! echo "$SUM" | grep -qE '[0-9]+ errors?' && cut=1
if [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1140T $LABEL: stopped by the clock or a signal (rc $prc), leaf $([ -e $LEAF ] && echo converted || echo missing): resumable"; exit 7
fi
echo "T1140T_PYTEST_FAIL $LABEL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1140T_INPUT' run.last.log | head -1 | cut -c1-300)"; exit 6
