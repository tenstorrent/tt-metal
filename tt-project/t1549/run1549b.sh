#!/bin/bash
# run1549b.sh <arm label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1549 (a copy of run1513.sh, names changed; the plan is the list of decode arms): one load as arm O of task 1513, no clip rendered,
# the reference latent of Mystic seed 44 through the device VAE decode once per arm (drive_t1549.py). What follows is task 1513's text:
# the tree's Euler, which is what serving runs). A copy of task #1430's run1430.sh, names changed only, on the
# ltx-rt head f0920c13c067. One model load, then the plan's clips (drive_t1549.py; arms in task 1430's RULE-1430-ADDENDUM.txt B):
# the start-picture job (case ex4) and the first+last job (case ex4fl), 10 s (243 frames) or 4 s (97), 1344x768, kept
# as lossless yuv420p frames. The served arm runs under serving's own sampler file ($D/h3_sampler.py, a copy).
#   label mys  served Mystic (0.25): /home/sulphur/models/v1/v1tm025.safetensors (layout comfy_pruned), read only.
#   label m75  Mystic at 0.75:       /home/sulphur/models/v1/v1tm.safetensors (layout comfy_pruned), read only.
# Load, as serving's worker: H3_SOL_ATTN=0, MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced,
# MINIMAX_H3_FF_UP_MM_FIDELITY=lofi, MINIMAX_H3_SDPA_MM_FIDELITY=lofi, H3_VAE_TILE_OVERLAP=32 (serving's decode
# overlap for this model: clips of earlier tasks, decoded at the tree's default, enter no row with these), and
# MINIMAX_H3_LOWRES_UPSCALER (built at load, used only by a two-pass request).
# Per request the driver sets the arm's keys and removes them after the clip. Set for every clip alike:
# MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no
# warm-up runs anyway). A structure copy of task 1402's run1402.sh (task 1140's build worktree t1140-land, whose
# sources match the head; the tree copy and kernel cache are this task's copies of task 1430's, under data/t1437).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
SHA=3d34f00c1cc0d88fd3f9c11f9c32ee9d78a90028
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1418; D=$(cd "$(dirname "$0")" && pwd); RO=/home/smarton/fasth3/data/t1437; OUT=/home/smarton/fasth3/data/t1549/out
# task 1437: R is task 1418's staged inputs (weights cache, cases, frames), read only; RO holds this task's hardlink copies of its
# tree and kernel cache, and the output.
# Clips added to a job already in the broker line (update of 01:25 PST 12-07: the 4 + 3 Euler candidate H4x beside, from the
# same seed, in no job of its own): optional, rendered after the plan's clips, before the other optional clips.
X=$D/opt-extra-$LABEL.txt; [ ! -s $X ] || OPT=$(tr -d ' \n' < $X)${OPT:+,$OPT}
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$RO/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1549_INPUT task 1140's build is not finished clean"; exit 3; }
W=/home/smarton/fasth3/data/t1549/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1549_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1549_INPUT no tree copy of $SHA at $W"; exit 3; }
# job B: the build is task 1140's, whose kernel cache is warm. Its sources may differ from the head only in the files
# of commit f1d42f712847 (compile-only warm-up: a path this job does not take, warmup=False, no TT_DIT_WARM_BUILD_ONLY).
EXC=$(git -C $B diff --name-only f1d42f712847^ f1d42f712847 -- ttnn tt_metal | sed 's/^/:!/')
[ -n "$EXC" ] || { echo "T1549_INPUT commit f1d42f712847 not found in $B"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal $EXC || { echo "T1549_INPUT build worktree sources differ from $want outside commit f1d42f712847"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' $EXC || { echo "T1549_INPUT the build $BUILD differs from $want outside kernels and commit f1d42f712847"; exit 3; }
[ -z "${TT_DIT_WARM_BUILD_ONLY:-}" ] || { echo "T1549_INPUT TT_DIT_WARM_BUILD_ONLY is set"; exit 3; }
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
unset T1549_ADAPTER
# task 1549 arm labels: S (as served), O (AGMM accurate, FF-up HiFi2, SDPA HiFi2), SS (S + SDPA HiFi2), SA (S + AGMM accurate), SF (S + FF-up HiFi2).
# The driver knows two labels: mys and mysacc (O); every arm other than O runs as mys with its own load keys.
ARM=$LABEL; case $ARM in S | SS | SA | SF) LABEL=mys ;; O | P | B) LABEL=mysacc ;; *) echo "T1549_INPUT unknown arm $ARM"; exit 2 ;; esac
case $LABEL in
mys | mysacc) export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
  export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1tm025.safetensors
  WEIGHTS=$H3_TRANSFORMER_FILE
  LEAFDIR=comfy_pruned_v1tm025_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln ;;
m75) export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
  export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1tm.safetensors
  WEIGHTS=$H3_TRANSFORMER_FILE
  LEAFDIR=comfy_pruned_v1tm_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln ;;
*) echo "T1549_INPUT unknown label $LABEL"; exit 2 ;;
esac
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
# label mysacc (task 1437): served Mystic 0.25 with the three matmul settings serving still runs fast set accurate
# (to_qkv is hifi2 in serving already); nothing else differs from label mys.
[ "$LABEL" != mysacc ] || export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2
[ "$ARM" != SS ] || export MINIMAX_H3_SDPA_MM_FIDELITY=hifi2
[ "$ARM" != SA ] || export MINIMAX_H3_AGMM_MODE=accurate
[ "$ARM" != SF ] || export MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2
export T1549_ARM=$ARM
[ "$ARM" != P ] || export T1549_RESERVE=15,30  # job 2 (252 s: job 1 ran 167.9 s, plus half): seconds an arm must have left to start
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
export H3_VAE_TILE_OVERLAP=32  # serving sets it at load for this model (EROS_V1_VAE_ENV)
export T1549_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER H3_VAE_TILE_OVERLAP"
export H3_SOL_ATTN=0
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$OUT/$ARM
export T1549_ROOT=$O T1549_LABEL=$LABEL T1549_REFLAT=/home/smarton/fasth3/data/t1437/ref/mystic-s44/p2-latent-video.npy T1549_CASES=$R/cases.json T1549_FRAMES=$R/frames T1549_PLAN=$PLAN T1549_OPT=$OPT
export T1549_SAMPLER=$P/t1418/h3_sampler.py
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $WEIGHTS $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER \
  $T1549_CASES $T1549_FRAMES/ex4-first.png $T1549_FRAMES/ex4-last.png $T1549_SAMPLER $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1549_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1549_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1549 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, file ${H3_TRANSFORMER_FILE:-none}, model folder $MINIMAX_H3_MODEL_PATH, adapter ${T1549_ADAPTER:-none}, leaf $LEAFDIR, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1549b.py
if [ "${T1549_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1549_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $RO/tmp && T1549_ROOT=$RO/tmp/collect T1549_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1549) || rc=$?
  [ $rc != 0 ] || (cd $RO/tmp && T1549_ROOT=$RO/tmp/collect T1549_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider "$DRV" -k test_collect_names) || rc=$?  # no device: the names the job uses
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1549' $DRIVER 2>/dev/null || { echo "T1549_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $RO/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1549_COMMIT=$want
export HOME=$O/home T1549_DEADLINE=$((START + BUDGET - 40)) T1549_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1549_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" file "${H3_TRANSFORMER_FILE:-none}" model "$MINIMAX_H3_MODEL_PATH" adapter "${T1549_ADAPTER:-none}" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1549_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1549 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1549 $LABEL: ok"; exit 0; fi
  echo "T1549 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1549 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1549 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1549_PYTEST_FAIL $LABEL rc=$prc"; exit 6
