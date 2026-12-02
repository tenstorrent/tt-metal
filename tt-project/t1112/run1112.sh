#!/bin/bash
# run1112.sh <ltx-rt commit> <label> [<budget s, at most 570>|check]
# One blx04 broker job of task #1112: one model load, then case ex4 (start frame only, 10 s, 1344x768, 8 forwards,
# sound) at seeds 42 and 44, each kept as lossless yuv420p frames + waveform (the crf 17 export and the strip:
# post1112.sh).
#   label   weights
#   attn    the served Turbo file; drive_t1112.py puts the served Mystic 0.25 file's 100 attention tensors in its
#           place in memory at load (whole tensors); the converted weights are never cached (create_cache off) and
#           cache-attn holds the other components only
#   mlp     the same with the 100 MLP tensors; cache-mlp
#   cand    Turbo with the LoRA author's MLP-only file fused at 0.25 (a file under the data folder, written by
#           t1049/fuse_det.py); never cached either; cache-cand
# Environment as run1109.sh's (the sweep task's jobs, whose clips are the ends): H3_SOL_ATTN=0 at load, so every
# forward is dense, and MINIMAX_H3_LOWRES_STEPS=0. Ends itself before its limit: 600 s, never more (user msg #945).
# exit: 0 both seeds kept, 7 stopped by the clock or a signal, or a seed left (resumable), 6 the test failed,
# 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1112; D=$P/t1112
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1112_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1112_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1112_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1112_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_PROMPT_REUSE=0 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 H3_TRANSFORMER_LAYOUT=comfy_pruned \
  H3_SOL_ATTN=0
TURBO=/home/sulphur/models/v1/v1t.safetensors; M025=/home/sulphur/models/v1/v1tm025.safetensors
CAND=$R/cand/v1t-mlpfile025.safetensors
case $LABEL in
attn|mlp) export H3_TRANSFORMER_FILE=$TURBO T1112_ARM=$LABEL ;;
cand) export H3_TRANSFORMER_FILE=$CAND T1112_ARM=file ;;
*) echo "T1112_INPUT unknown label $LABEL"; exit 2 ;;
esac
export TT_DIT_CACHE_DIR=$R/cache-$LABEL
E=$TT_DIT_CACHE_DIR/minimax-h3
O=$R/out/$LABEL
DRIVER=$D/drive_t1112.py
export T1112_ROOT=$O T1112_CASES=$R/in/cases.json T1112_FRAME=$R/in/ex4-first.png T1112_TURBO=$TURBO T1112_MYSTIC=$M025 \
  T1112_SEEDS=${T1112_SEEDS:-42,44}
for f in $DRIVER $H3_TRANSFORMER_FILE $TURBO $M025 $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1112_CASES $T1112_FRAME $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1112_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1112_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ -z "$(ls -d $E/comfy_pruned_* 2>/dev/null | head -1)" ] || { echo "T1112_INPUT a transformer leaf is under $E: a cache could serve the pick"; exit 3; }
(cd $R/in && sha256sum -c --quiet SHA256) || { echo "T1112_INPUT the start frame or the case list changed"; exit 3; }
if [ "$BUDGET" = check ] && [ ! -e $D/gate.passed ]; then
  # Our first job goes behind the strength sweep (the task's order on the box): only once a job of task #1109 is in
  # the broker's queue or its recent list, or 30 minutes after our weights were ready (a note then says so). The
  # chain waits here.
  ready=$(cat $R/ready)
  sweep() { tt-device-mcp status 2>/dev/null | grep '/t1109/' | head -1; }
  until s=$(sweep) && [ -n "$s" ]; do
    if [ $(( $(date +%s) - ready )) -ge 1800 ]; then
      s="no job of task #1109 in the 30 minutes after the weights were ready"
      ttp note "task #1112: no job of task #1109 reached the blx04 broker in the 30 minutes after our weights were ready: our first job is submitted now, as the task's order allows" > /dev/null 2>&1 || true
      break
    fi
    sleep 60
  done
  echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $s" > $D/gate.passed
fi
last=$(tail -1 $D/chain1112.jobs 2>/dev/null | awk '{ print $2 }')
if [ "$BUDGET" = check ] && [ -n "$last" ] && [ ! -e $D/gate.after-$last ]; then
  # The sweep goes first between our jobs too (as task #1108's chain does): after a job of ours ended, the next is
  # submitted only once a job of task #1109 is queued or running on blx04 or was submitted after ours; after 30
  # minutes with none, submit and say so in a note.
  ended=$(stat -c %Y $D/chain1112.jobs)
  while :; do
    s=$(timeout 40 tt-device-mcp status 2>/dev/null | awk -v last="$last" '/^RECENT/ { r = 1; next }
      r && $3 ~ /^[0-9]+$/ && /\/t1109\// && ($8 == "queued" || $8 == "running" || $3 + 0 > last + 0) { print "job " $3 " " $8; exit }')
    [ -z "$s" ] || break
    if [ $(( $(date +%s) - ended )) -ge 1800 ]; then
      s="no job of task #1109 in the 30 minutes after our job $last ended"
      ttp note "task #1112: no job of task #1109 reached the blx04 broker in the 30 minutes after our job $last ended: our next job ($LABEL) is submitted now" > /dev/null 2>&1 || true
      break
    fi
    sleep 60
  done
  echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $s" > $D/gate.after-$last
fi
[ "$BUDGET" != check ] || { echo "T1112 check ok: $LABEL on $SHA, build $BUILD, arm $T1112_ARM, seeds $T1112_SEEDS, file $H3_TRANSFORMER_FILE"; exit 0; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1112_DEADLINE=$((START + BUDGET - 40)) T1112_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1112_JOB" cache "$TT_DIT_CACHE_DIR" arm "$T1112_ARM" seeds "$T1112_SEEDS" file "$H3_TRANSFORMER_FILE"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1112_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1112_job 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if grep -q 'left: none' $O/done 2>/dev/null; then echo "T1112 $LABEL: ok"; exit 0; fi
  echo "T1112 $LABEL: the test passed but a seed is left ($(cat $O/done $O/stopped 2>/dev/null | tr '\n' ' ')): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1112 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1112_PYTEST_FAIL $LABEL rc=$prc"; exit 6
