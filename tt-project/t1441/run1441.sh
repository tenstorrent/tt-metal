#!/bin/bash
# run1441.sh <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1441 (user msg 3552; the Mystic background line of msg 3283): Mystic as served on the
# FreshMart owl start picture (case ex1), seeds 44, 42 and 43, arm S, with the text matched to the picture (case ex1p)
# and the text as written (case ex1), from the start noise of task 1418's control. A copy of task #1418's run1418.sh
# (names changed; the inputs are read from task 1418's staged folder, the tree copy, kernel cache, cases and output
# are this task's, as task 1437's copy does), on the ltx-rt head f0920c13c067. One model load, then the plan's clips
# (drive_t1441.py), 10 s (243 frames) 1344x768, kept as lossless yuv420p frames. The served arm runs under serving's
# own sampler file ($D/h3_sampler.py, a copy of task 1418's copy).
#   label mys  served Mystic (0.25): /home/sulphur/models/v1/v1tm025.safetensors (layout comfy_pruned), read only.
# Load, as serving's worker: H3_SOL_ATTN=0, MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced,
# MINIMAX_H3_FF_UP_MM_FIDELITY=lofi, MINIMAX_H3_SDPA_MM_FIDELITY=lofi, H3_VAE_TILE_OVERLAP=32 (serving's decode
# overlap for this model), and MINIMAX_H3_LOWRES_UPSCALER (built at load, used only by a two-pass request).
# Per request the driver sets the arm's keys and removes them after the clip. Set for every clip alike:
# MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no
# warm-up runs anyway). Build: task 1140's build worktree t1140-land, whose sources match the head; prep1441.sh
# stages the tree copy, the kernel cache copy and the cases.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=f0920c13c0670a170ab52df4b971500092d69205
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1418; D=$(cd "$(dirname "$0")" && pwd); RO=/home/smarton/fasth3/data/t1441
# R is task 1418's staged inputs (weights cache, frames), read only; RO holds this task's tree copy, kernel cache copy, cases and output.
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$RO/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1441_INPUT task 1140's build is not finished clean"; exit 3; }
W=$RO/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1441_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1441_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1441_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1441_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$RO/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_SOL_POOLED \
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
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
unset T1441_ADAPTER
case $LABEL in
mys) export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
  export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1tm025.safetensors
  WEIGHTS=$H3_TRANSFORMER_FILE
  LEAFDIR=comfy_pruned_v1tm025_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln ;;
m75) export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
  export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1tm.safetensors
  WEIGHTS=$H3_TRANSFORMER_FILE
  LEAFDIR=comfy_pruned_v1tm_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln ;;
*) echo "T1441_INPUT unknown label $LABEL"; exit 2 ;;
esac
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
export H3_VAE_TILE_OVERLAP=32  # serving sets it at load for this model (EROS_V1_VAE_ENV)
export T1441_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER H3_VAE_TILE_OVERLAP"
export H3_SOL_ATTN=0
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$RO/out/$LABEL
CASES=$RO/cases.json  # the owl control (ex1, ex1p); a plan of task 1418's locked-text cells reads cases-lk.json (prep1441k.sh)
case "$PLAN,$OPT" in *ex4lk*) CASES=$RO/cases-lk.json ;; esac
export T1441_ROOT=$O T1441_LABEL=$LABEL T1441_CASES=$CASES T1441_FRAMES=$R/frames T1441_PLAN=$PLAN T1441_OPT=$OPT
export T1441_SAMPLER=$D/h3_sampler.py
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $WEIGHTS $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER \
  $T1441_CASES $T1441_FRAMES/ex4-first.png $T1441_FRAMES/ex4-last.png $T1441_FRAMES/ex1-first.png $T1441_FRAMES/ex6-first.png $T1441_SAMPLER $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1441_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1441_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1441 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, file ${H3_TRANSFORMER_FILE:-none}, model folder $MINIMAX_H3_MODEL_PATH, adapter ${T1441_ADAPTER:-none}, leaf $LEAFDIR, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1441.py
if [ "${T1441_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1441_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $RO/tmp && T1441_ROOT=$RO/tmp/collect T1441_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1441) || rc=$?
  # the plan's tokens, read as the job will read them
  (cd $RO/tmp && T1441_ROOT=$RO/tmp/collect T1441_DEADLINE=0 PYTHONPATH=$W:${PYTHONPATH:-} python -c '
import importlib.util, sys
spec = importlib.util.spec_from_file_location("drv", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for t in m.PLAN + m.OPT:
    c = m.clip_of(t)
    print("T1441 token", t, c["kind"], c["frames"], c["width"], c["height"], c["ran"], sorted(c["files"]), {k.replace("MINIMAX_H3_", ""): v for k, v in c["env"].items()},
          "no picture" if not c["files"] else "text-only" if c["env"].get("MINIMAX_H3_PROMPT_KEYFRAMES") == "0" else "picture in the prompt", c["group"])
' "$DRV") || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1441' $DRIVER 2>/dev/null || { echo "T1441_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $RO/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1441_COMMIT=$want
export HOME=$O/home T1441_DEADLINE=$((START + BUDGET - 40)) T1441_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1441_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" file "${H3_TRANSFORMER_FILE:-none}" model "$MINIMAX_H3_MODEL_PATH" adapter "${T1441_ADAPTER:-none}" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1441_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1441 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1441 $LABEL: ok"; exit 0; fi
  echo "T1441 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1441 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1441 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1441_PYTEST_FAIL $LABEL rc=$prc"; exit 6
