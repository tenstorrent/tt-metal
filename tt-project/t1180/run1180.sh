#!/bin/bash
# run1180.sh <budget s, at most 570>|check <tag> [<plan>] [<optional plan>]
# The blx04 broker job of task #1180: one ref2va model load of the low-step ErosMax file (v1t.safetensors,
# comfy_pruned) on the ltx-rt head named in COMMIT.<tag> beside this script, with no switch set, then the plan's
# reference clips (10 s, 1344x768) into out-<tag>/. Tree copy and fixtures: prep1180.sh <tag>.
# plan: comma list of <case>-f<forwards>-<arm>-s<seed> (drive_t1180.py: arm a no switch, arm b H3_SOL_ATTN=0).
# Caches reused in place, named here so the disk pass of 20:00 PST 12-02 leaves them (task #1165's prep script made
# them; the links in the weight cache go to #807's v1t leaf and #828's VAE decoder leaf):
#   /home/smarton/fasth3/data/t1165/jit          kernel cache (TT_METAL_CACHE)
#   /home/smarton/fasth3/data/t1165/dit_cache    converted-weight links (TT_DIT_CACHE_DIR)
#   /home/smarton/fasth3/data/t807/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln
#   /home/smarton/fasth3/data/t828/dit_cache/minimax-h3/vae_decoder_t7_h16_w16_pxdenorm
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
BUDGET=${1:?budget}; TAG=${2:?tag}; PLAN=${3:-}; OPT=${4:-}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1180; D=$P/t1180
JIT=/home/smarton/fasth3/data/t1165/jit; DIT=/home/smarton/fasth3/data/t1165/dit_cache
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build)  # the build past the weekly main merge
SHA=$(head -1 $D/COMMIT.$TAG 2>/dev/null); [ ${#SHA} = 40 ] || { echo "T1180_INPUT no commit in $D/COMMIT.$TAG"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1180_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1180_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1180_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1180_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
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
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_TRANSFORMER_LAYOUT=comfy_pruned TT_DIT_CACHE_DIR=$DIT \
  H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/comfy_pruned_v1t_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
[ -n "$PLAN" ] || { echo "T1180_INPUT no plan"; exit 2; }
O=$R/out-$TAG
export T1180_ROOT=$O T1180_CASES=$R/fixtures/cases.json T1180_PLAN=$PLAN T1180_OPT=$OPT T1180_SHA=$SHA
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer_ref \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $T1180_CASES $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1180_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1180_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1180 check ok: v1t on $SHA, build $BUILD, out $O, plan $PLAN, optional ${OPT:-none}"; exit 0; }
DRIVER=$D/drive_t1180.py
if [ "${T1180_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1180_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1180_ROOT=$R/tmp/collect T1180_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1180) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1180' $DRIVER 2>/dev/null || { echo "T1180_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1180_DEADLINE=$((START + BUDGET - 40)) T1180_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' SHA "$SHA" left "$left" job "$T1180_JOB" cache "$TT_DIT_CACHE_DIR" jit "$TT_METAL_CACHE" plan "$PLAN" opt "$OPT" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER|H3_TRANSFORMER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1180_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1180 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1180: ok"; exit 0; fi
  echo "T1180: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1180: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1180_PYTEST_FAIL rc=$prc"; exit 6
