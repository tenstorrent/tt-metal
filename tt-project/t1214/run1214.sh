#!/bin/bash
# run1214.sh <label> <budget s, at most 570>|check <plan>
# The blx04 broker job of task #1214: one model load on the ltx-rt head named in COMMIT.run beside this script, with
# every change of ours off (variant d of tasks 1140 and 1187), then the plan's three requests of Sulphur 3 at 50 steps,
# 22 frames at 448x256 from the start noise of the ComfyUI reference (task 1188's ref1188.py, read in place): arm b the
# free run with every forward's input, output and stepped latent read, arm a each forward on ComfyUI's own input, arm f
# the free run with the Euler step kept on the host in float32 (RULE-EXT-F.txt).
# The task's jobs may take 10 box-minutes together: each job adds its seconds to box-seconds.txt in the data folder
# when it ends, and a later job runs only in what is left of the 600 s.
# Tree copy, kernel cache, converted-weight links and copies: prep1214.sh. From t1188/run1188.sh.
# label: s3.d = Sulphur 3 (/home/smarton/models/sulphur-3/s3.safetensors, comfy_pruned), the four matmul speed
#   defaults off (accurate all-gather matmul, HiFi4 QKV, feed-forward and attention matmuls), no step cache, no
#   precomputed adaLN tables, the VAE decode at HiFi4. The driver sets Sol out and no low-resolution steps at the request.
# plan: comma list of ex4r-r-f<forwards>-<b|a|f>-s<seed> (drive_t1214.py).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:?budget}; PLAN=${3:-}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1214; D=$P/t1214
B=$P/worktrees/t1140-land; BUILD=$(cat $D/COMMIT.build)  # the build past the weekly main merge
SHA=$(head -1 $D/COMMIT.run 2>/dev/null); [ ${#SHA} = 40 ] || { echo "T1214_INPUT no commit in $D/COMMIT.run"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1214_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1214_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1214_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1214_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit-tip
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_POOLED H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE
# The run scripts' standing settings (tasks 1125, 1143, 1165, 1166): where the weights and caches are, a fixed clip
# length, traced forwards, no decode warm-up at the load. None of them is one of the four speed defaults or a request switch.
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
S3=/home/smarton/models/sulphur-3/s3.safetensors
case $LABEL in
s3.d) export H3_TRANSFORMER_FILE=$S3 H3_TRANSFORMER_LAYOUT=comfy_pruned
  # Every change of ours off at the load (task 1187's variant d): Sulphur 3's file is not in the tree's off list.
  export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 \
    MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_DECODER_MM_FIDELITY=HiFi4
  LEAF=comfy_pruned_s3_$(stat -Lc %s $S3 2>/dev/null)_resident_adaln ;;
*) echo "T1214_INPUT unknown label $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
[ -n "$PLAN" ] || { echo "T1214_INPUT no plan"; exit 2; }
O=$R/out/$LABEL
export T1214_ROOT=$O T1214_LABEL=$LABEL T1214_CASES=$R/cases.json T1214_FRAME448=$R/frames/ex4-first-448x256.png \
  T1214_REF=/home/smarton/fasth3/data/t1188/ref T1214_PLAN=$PLAN T1214_SHA=$SHA
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162 \
  $T1214_CASES $T1214_FRAME448 $TT_METAL_CACHE \
  $T1214_REF/ex4-s44-f22/noise-video.npy $T1214_REF/ex4-s44-f22/noise-audio.npy $T1214_REF/ex4-s44-f22/sigmas.npy \
  $(for n in $(seq 0 48); do for k in video audio; do echo $T1214_REF/ex4-s44-f22/x-in-$n-$k.npy $T1214_REF/ex4-s44-f22/x0-$n-$k.npy; done; done); do
  [ -e "$f" ] || { echo "T1214_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1214_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SWITCHES=$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|REFINE|MM_|VIDEO_SHIFT|AUDIO_SHIFT)|H3_VAE_DECODER|H3_STEPS)' | sort | tr '\n' ' ')
REQUEST="H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0"  # what drive_t1214.py sets at the request (REQUEST_ENV), and nothing else
[ "$BUDGET" != check ] || { echo "T1214 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, file ${H3_TRANSFORMER_FILE:-none}, load switches '${SWITCHES}', request switches '$REQUEST'"; exit 0; }
DRIVER=$D/drive_t1214.py
if [ "${T1214_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1214_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1214_ROOT=$R/tmp/collect T1214_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1214) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1214' $DRIVER 2>/dev/null || { echo "T1214_INPUT the driver $DRIVER is not ready"; exit 3; }
USED=$(awk '{s += $2} END {print s + 0}' $R/box-seconds.txt 2>/dev/null); USED=${USED:-0}
trap 'echo "${T1214_JOB:-job} $(( $(date +%s) - START )) $(date -u +%FT%TZ)" >> $R/box-seconds.txt' EXIT
[ $((600 - USED)) -ge 150 ] || { echo "T1214_INPUT box-minutes used up: $USED s of 600 taken by earlier jobs"; exit 6; }
[ "$BUDGET" -le $((600 - USED)) ] || BUDGET=$((600 - USED))
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1214_DEADLINE=$((START + BUDGET - 40)) T1214_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' SHA "$SHA" LABEL "$LABEL" left "$left" job "$T1214_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" \
  file "${H3_TRANSFORMER_FILE:-none}" layout "${H3_TRANSFORMER_LAYOUT:-none}" load_switches "'${SWITCHES}'" request_switches "'$REQUEST' (set by the driver at the request)"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1214_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1214 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1214: ok"; exit 0; fi
  echo "T1214: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1214: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1214_PYTEST_FAIL rc=$prc"; exit 6
