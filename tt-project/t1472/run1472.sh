#!/bin/bash
# run1472.sh <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1472 (user msg 3815; a copy of task 1460's run1460.sh, names changed): one model load, then the plan's clips (drive_t1472.py) at
# 1344x768 from the same start noise, kept as lossless yuv420p frames. Tree: the ltx-rt tip 74d30a3909cd (task 1140's
# build worktree t1140-land, whose C++ sources match it; the tree copy, weights cache and kernel cache are task 1422's,
# as task 1460 used them). Rule: /home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt, its last block.
# Set at load under every label: H3_SOL_ATTN=0 (no Sol, full attention), MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's
# worker default), LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
#   label srv  serving's ErosMax load (github/main c2579e5c3216 ltx_server/h3.py) of the low-step file v1t:
#              MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced, MINIMAX_H3_FF_UP_MM_FIDELITY=lofi,
#              MINIMAX_H3_SDPA_MM_FIDELITY=lofi, H3_VAE_TILE_OVERLAP=32, MINIMAX_H3_LOWRES_UPSCALER.
#   label v1n  the full-steps ErosMax file v1n: no matmul switch set (the tree's own for the file: full all-gather pins,
#              HiFi2 matmuls), H3_VAE_TILE_OVERLAP=32 so its decode is the served one, no upscaler (one pass only).
#   label off  srv with every speed default of ours off: MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2,
#              MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 (QKV is hifi2 already), H3_VAE_TILE_OVERLAP=64 (tt-metal main's decode
#              overlap), MINIMAX_H3_STEP_CACHE=0, H3_VAE_ASSEMBLE_BESIDE_DECODE=0. Left on, exact by construction and
#              part of the cached weights: the adaLN precompute and the folded norm weight.
#   labels ba / bf / bs / bv  srv with one switch off: AGMM accurate / FF_UP hifi2 / SDPA hifi2 / overlap 64.
# Per request the driver sets the sampler, the two-pass keys, MINIMAX_H3_PROMPT_KEYFRAMES and MINIMAX_H3_PROMPT_REUSE (1 for the -pa, -pb, -pc calls, else 0).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1422; D=$P/t1472; RO=/home/smarton/fasth3/data/t1472
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1472_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1472_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1472_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1472_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1472_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$RO/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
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
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_PROMPT_KEYFRAMES CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
case $LABEL in
srv | off | ba | bf | bs | bv) STEM=v1t ;;
v1n) STEM=v1n ;;
*) echo "T1472_INPUT unknown label $LABEL"; exit 2 ;;
esac
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
export H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export T1472_LOAD_KEYS="H3_SOL_ATTN H3_VAE_TILE_OVERLAP MINIMAX_H3_DYNAMIC_LENGTH"
if [ $STEM = v1t ]; then
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
  export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
  T1472_LOAD_KEYS="$T1472_LOAD_KEYS MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER"
fi
case $LABEL in
off)
  export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 \
    H3_VAE_TILE_OVERLAP=64 MINIMAX_H3_STEP_CACHE=0 H3_VAE_ASSEMBLE_BESIDE_DECODE=0
  T1472_LOAD_KEYS="$T1472_LOAD_KEYS MINIMAX_H3_STEP_CACHE H3_VAE_ASSEMBLE_BESIDE_DECODE" ;;
ba) export MINIMAX_H3_AGMM_MODE=accurate ;;
bf) export MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 ;;
bs) export MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 ;;
bv) export H3_VAE_TILE_OVERLAP=64 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$RO/out/$LABEL
export T1472_ROOT=$O T1472_LABEL=$LABEL T1472_CASES=$RO/cases.json T1472_FRAMES=$RO/frames T1472_PLAN=$PLAN T1472_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER \
  $T1472_CASES $T1472_FRAMES/ex4-first.png $T1472_FRAMES/ex4-last.png $T1472_FRAMES/ex6-first.png $T1472_FRAMES/ex6-last.png $T1472_FRAMES/ex2-first.png $T1472_FRAMES/ex2-last.png $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1472_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1472_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1472 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, file $H3_TRANSFORMER_FILE, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE|H3_VAE_ASSEMBLE)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1472.py
if [ "${T1472_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1472_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $RO/tmp && T1472_ROOT=$RO/tmp/collect T1472_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1472) || rc=$?
  # task 1472: the pictures each plan clip would get (the chain's end pictures in turn), printed with no device opened
  (cd $RO/tmp && T1472_ROOT=$RO/out/$LABEL T1472_DEADLINE=0 python -c "
import importlib.util, sys
s = importlib.util.spec_from_file_location('drv', '$DRV'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
for t in m.PLAN + m.OPT:
    c = m.clip_of(t); print('T1472 pictures', c['name'], c['kind'], c['frames'], 'prev', c['prev'], {k: v.split('/')[-1] for k, v in c['files'].items()})
") || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1472' $DRIVER 2>/dev/null || { echo "T1472_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $RO/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1472_COMMIT=$want
export HOME=$O/home T1472_DEADLINE=$((START + BUDGET - 40)) T1472_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1472_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" file "$H3_TRANSFORMER_FILE" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE|H3_VAE_ASSEMBLE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1472_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1472 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1472 $LABEL: ok"; exit 0; fi
  echo "T1472 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1472 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1472 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1472_PYTEST_FAIL $LABEL rc=$prc"; exit 6
