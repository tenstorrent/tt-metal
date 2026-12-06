#!/bin/bash
# run1385.sh <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1385 (order o497): the device test of the per-request key MINIMAX_H3_PROMPT_KEYFRAMES
# on its landing head 3170ed33b257. One model load of the low-step ErosMax file /home/sulphur/models/v1/v1t.safetensors,
# then the plan's clips (drive_t1385.py): the hedgehog ex4 start-picture clip, 10 s (243 frames), 1344x768, two passes
# 8 + 3 as served, with the key unset (arm unset), set to 1 (arm one) and set to 0 (arm zero: text-only prompt), from
# the noise of task #1380's clips, kept as lossless yuv420p frames. A structure copy of task #1380's run1380.sh
# (task 1140's build worktree t1140-land, whose sources match the head; the tree copy, weights cache and kernel cache
# prep1385.sh staged).
#   label srv   serving's ErosMax load: H3_SOL_ATTN=0, MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced,
#               MINIMAX_H3_FF_UP_MM_FIDELITY=lofi, MINIMAX_H3_SDPA_MM_FIDELITY=lofi, MINIMAX_H3_LOWRES_UPSCALER.
# Per request the driver sets MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_STEPS=8, MINIMAX_H3_LOWRES_SCALE=2/3,
# MINIMAX_H3_LOWRES_UPSCALE=learned, MINIMAX_H3_REFINE_STEPS=3, MINIMAX_H3_PROMPT_REUSE=0 and the arm's key.
# Set for every clip alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
# label srv runs the landed key commit; label p2 the head named in p2.head (the default for the cell, piece 2);
# label p3 the head named in p3.head with the served Mystic file (the Mystic cell's default)
case $LABEL in p2|p3|w2|w3|x2|x3|y2|y3|z2|z3|v2|v3|n2|c2) SHA=$(cat /home/smarton/fasth3/data/t1385/$LABEL.head 2>/dev/null) ;; *) SHA=3170ed33b25739852fdc01e2ad2d18bf046d89a6 ;; esac
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1385; D=$P/t1385; RO=$R
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$RO/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1385_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1385_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1385_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1385_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1385_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
srv|p2|w2|x2|y2|z2|v2|n2|c2) STEM=v1t ;;
p3|w3|x3|y3|z3|v3) STEM=v1tm025 ;;
*) echo "T1385_INPUT unknown label $LABEL"; exit 2 ;;
esac
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
export T1385_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER"
export H3_SOL_ATTN=0
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$RO/out/$LABEL
export T1385_ROOT=$O T1385_LABEL=$LABEL T1385_CASES=$R/cases.json T1385_FRAMES=$R/frames T1385_PLAN=$PLAN T1385_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER \
  $T1385_CASES $T1385_FRAMES/ex4-first.png $T1385_FRAMES/ex4-last.png $T1385_FRAMES/ex4-first-768x1344.png $T1385_FRAMES/ex1-first-768x1344.png $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1385_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1385_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1385 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, file $H3_TRANSFORMER_FILE, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1385.py
if [ "${T1385_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1385_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $RO/tmp && T1385_ROOT=$RO/tmp/collect T1385_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1385) || rc=$?
  # the plan's tokens, read as the job will read them
  (cd $RO/tmp && T1385_ROOT=$RO/tmp/collect T1385_DEADLINE=0 PYTHONPATH=$W:${PYTHONPATH:-} python -c '
import importlib.util, sys
spec = importlib.util.spec_from_file_location("drv", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for t in m.PLAN + m.OPT:
    c = m.clip_of(t)
    print("T1385 token", t, c["kind"], c["frames"], c["width"], c["height"], c["ran"], sorted(c["files"]), {k[11:]: v for k, v in c["env"].items()},
          "text-only" if c["arm"] == "zero" or c["arm"] in m.TEXT_DEFAULT.get(m.LABEL, ()) else "frames in the prompt")
' "$DRV") || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1385' $DRIVER 2>/dev/null || { echo "T1385_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $RO/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1385_COMMIT=$want
export HOME=$O/home T1385_DEADLINE=$((START + BUDGET - 40)) T1385_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1385_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" file "$H3_TRANSFORMER_FILE" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1385_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1385 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1385 $LABEL: ok"; exit 0; fi
  echo "T1385 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1385 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1385 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1385_PYTEST_FAIL $LABEL rc=$prc"; exit 6
