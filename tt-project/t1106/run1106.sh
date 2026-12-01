#!/bin/bash
# t1106 device job. Usage: run1106.sh <commit> <label> [<budget s>|check]
#   Both labels run drive_t1106.py with the learned upscaler loaded: parity and time of the net at first-pass latents
#   30x40, 26x46 and 32x56 against the host upscaler, before and after the requests.
#   label rows: plus the two-pass request with kind learned at 1024x768 (two scenes), the request without settings
#     (bytes of task 1102), the 1344x768 request of task 1104 and a 1024x768 repeat.
#   label land (the landing head's job): plus the request without settings and the learned request at 1024x768,
#     both again with the audio trace on as the serving worker's last warm request and served requests run, and
#     the alley request with the host upscale swapped in; upscales and bytes checked against job 990.
# Tree: the copy of <commit> under the task's data folder, on task 889's build. Ends itself before its limit: 600 s,
# never more (user msg #945).
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1106; D=$P/t1106
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1106_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1106_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1106_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1106_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }

source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC

case $LABEL in
rows|land)
  # the pipeline, one model load: task 1102's job environment plus the learned upscaler's weights file.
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
  export H3_SOL_ATTN=0 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160  # every forward dense; AdaLN rows as task 1102's job
  export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
    MINIMAX_H3_PROMPT_REUSE=0 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1tm025.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
  export MINIMAX_H3_LOWRES_UPSCALER=$R/ref/upscaler.safetensors
  R94=/home/smarton/fasth3/data/t1094; E=$R/dit_cache/minimax-h3; L94=$R94/out/ad0eadcc6592-v1tm025
  R01=/home/smarton/fasth3/data/t1101; L01=$R01/out/ad0eadcc6592-v1tm025
  export T1106_ROOT=$R/$LABEL T1106_CASES=$P/t1094/cases.json T1106_CLIPS=$LABEL
  DRIVER=$D/drive_t1106.py; KEY=test_t1106_job; O=$R/$LABEL
  LEAF=$E/comfy_pruned_v1tm025_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln
  for f in $DRIVER $H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
    $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
    $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
    $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
    $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $T1106_CASES $TT_METAL_CACHE \
    $R94/frames/1344x768/c4-s42-f0.png $R94/frames/1344x768/c4-s42-f242.png $R94/frames/1344x768/ca-s6-f0.png \
    $R94/frames/1344x768/ca-s6-f242.png $L94/p1-046-fl-c4-s42.safetensors $L94/p1-046-fl-ca-s6.safetensors \
    $L94/up-046-fl-c4-s42.safetensors $L94/up-046-fl-ca-s6.safetensors $R/ref/up-unchunked-c4-s42.safetensors \
    $R/ref/up-unchunked-ca-s6.safetensors $R/ref/upscaler.safetensors $R/ref/prep.ok \
    $R01/frames/1024x768/c4-s42-f0.png $R01/frames/1024x768/c4-s42-f242.png $R01/frames/1024x768/ca-s6-f0.png \
    $R01/frames/1024x768/ca-s6-f242.png $L01/p1-p4x640-fl-c4-s42.safetensors $L01/p1-p4x640-fl-ca-s6.safetensors \
    $L01/p1-p4x736-fl-c4-s42.safetensors $L01/p1-p4x736-fl-ca-s6.safetensors $L01/up-l-p4x640-fl-c4-s42.safetensors \
    $L01/up-l-p4x640-fl-ca-s6.safetensors $L01/up-l-p4x736-fl-c4-s42.safetensors $L01/up-l-p4x736-fl-ca-s6.safetensors \
    $R/ref/up-unchunked-p4x640-c4-s42.safetensors $R/ref/up-unchunked-p4x640-ca-s6.safetensors \
    $R/ref/up-unchunked-p4x736-c4-s42.safetensors $R/ref/up-unchunked-p4x736-ca-s6.safetensors \
    $W/models/tt_dit/models/vae/minimax_h3/latent_upscaler_minimax_h3.py; do
    [ -e "$f" ] || { echo "T1106_INPUT missing $f"; exit 3; }
  done
  [ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1106_INPUT broken link under $R/dit_cache"; exit 3; } ;;
*) echo "T1106_INPUT unknown label $LABEL"; exit 2 ;;
esac
[ "$BUDGET" != check ] || { echo "T1106 check ok: $LABEL on $SHA, build $BUILD"; exit 0; }

left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
export HOME=$O/home T1106_DATA=$R T1106_DEADLINE=$((START + BUDGET - 40)) T1106_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1106_JOB" cache "$TT_METAL_CACHE"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1106_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k $KEY 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  echo "T1106 $LABEL: ok"; exit 0
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1106 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1106_PYTEST_FAIL $LABEL rc=$prc"; exit 6
