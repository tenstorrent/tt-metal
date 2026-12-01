#!/bin/bash
# t1105 device job, one model load. Usage: run1105.sh <commit> <label> [<budget s>|check]
#   label c1344: the 1344x768 cell; label c1024: the 1024x768 cell (drive_t1105.py; both resume by the .ok markers).
# Tree: this task's own detached worktree at <commit> (c1344: task 1104's landing 131ab76fe28e; c1024: task 1106's
# head 1e65a37d3ef8, whose rows-parity line says pass; read only from those tasks), on task 889's
# build. Every forward dense (H3_SOL_ATTN=0), the learned upscaler's weights at load. Ends itself before its limit:
# 600 s, never more (user msg #945). Made from tt-project/t1104/run1104.sh.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1105; D=$P/t1105
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$P/worktrees/t1105
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1105_job.py
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1105_INPUT budget $BUDGET over 570"; exit 2; }
case $LABEL in c1344|c1024|r1344|r1024) ;; *) echo "T1105_INPUT unknown label $LABEL"; exit 2 ;; esac
[ "$BUDGET" = check ] || rm -f $DRV  # a killed job's copy of the driver
want=$(git -C $W rev-parse HEAD 2>/dev/null); [ -n "$want" ] && [ "$want" = "$SHA" ] || { echo "T1105_INPUT worktree $W is at ${want:-nothing}, not $SHA"; exit 3; }
[ -z "$(git -C $W status --porcelain --untracked-files=all 2>/dev/null | grep -v 'drive_t1105_job.py$' | head -1)" ] || { echo "T1105_INPUT worktree $W is not clean"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1105_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1105_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }

source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
# the pipeline, one model load: task 1104's job environment (its port label)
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
export H3_SOL_ATTN=0 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160  # every forward dense; AdaLN rows hold both kinds (90 of 160)
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_PROMPT_REUSE=0 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1tm025.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1104/ref/upscaler.safetensors
E=$R/dit_cache/minimax-h3; O=$R/out; F=$R/frames/${LABEL#?}x768
[ "${LABEL#r}" = "$LABEL" ] || O=$R/out-landed  # the re-render on the landed commit keeps its own records
export T1105_ROOT=$O T1105_CASES=$P/t1094/cases.json T1105_FRAMES=$R/frames T1105_DIR=$D T1105_LABEL=$LABEL T1105_SHA=$SHA
DRIVER=$D/drive_t1105.py; KEY=test_t1105_job
LEAF=$E/comfy_pruned_v1tm025_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln
for f in $DRIVER $D/fasth3_ab.py $H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $T1105_CASES $TT_METAL_CACHE \
  $F/c4-s42-f0.png $F/c4-s42-f242.png $F/ca-s6-f0.png $F/ca-s6-f242.png $F/cx-s42-f0.png $F/cx-s42-f242.png \
  $MINIMAX_H3_LOWRES_UPSCALER $W/models/tt_dit/models/vae/minimax_h3/latent_upscaler_minimax_h3.py; do
  [ -e "$f" ] || { echo "T1105_INPUT missing $f"; exit 3; }
done
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1105_INPUT broken link under $R/dit_cache"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1105 check ok: $LABEL on $SHA, build $BUILD"; exit 0; }

left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
export HOME=$O/home T1105_DATA=$R T1105_DEADLINE=$((START + BUDGET - 40)) T1105_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1105_JOB" cache "$TT_METAL_CACHE"
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k $KEY 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  echo "T1105 $LABEL: ok"; exit 0
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1105 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1105_PYTEST_FAIL $LABEL rc=$prc"; exit 6
