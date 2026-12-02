#!/bin/bash
# run1123.sh <ltx-rt commit> <label> [<budget s, at most 570>|check] [<plan>] [<optional plan>]
# One blx04 broker job of task #1123: one model load, then the plan's clips (10 s, 1344x768, sound), each kept as
# lossless yuv420p frames + waveform (the crf 17 export, pairs, crops and strips: post1123.py on the CPU).
#   label  weights                                                                  forwards  kind
#   a1     non-Turbo 10Eros-Max (v1n) + LightX2V fl2v v1.3 merged in memory          4         rig-lx
#   a2     non-Turbo 10Eros-Max with Mystic V5 at 0.25 (v1nm025) + the same merge    4         rig-lx
#   a1s a2s  the same two with the tree's attention default for LightX2V (Sol switches unset)
#   a3 a4  v1n, v1nm025 + the HyperFlow adapter merged in memory, its own 9-point grid  8      rig-hf
#   a5     base H3 + LightX2V at 0.75 + Mystic V5 at 1.0 (the Mystic author's recipe)  12      rig-a5
#   lx     base H3 + LightX2V fl2v v1.3 as the tree runs it (cached device weights)  4         tree-lx
#   t8     10Eros-Max v1 Turbo (v1t) as served (cached device weights)               8         file
# rig: the tree merges no adapter onto a transformer file (the merge sits in _read_safetensors, a file is read by
# _read_transformer_state), so the driver adds the adapter to the converted state with the tree's own merge code
# and the device weights are built from that dict with the cache off (dit_cache_rig holds no transformer leaf).
# Attention: H3_SOL_ATTN=0 at load on every label but a1s/a2s, so every forward is dense and no ring matmul runs at
# LoFi; MINIMAX_H3_LOWRES_STEPS=0 on those labels too (no low-res first steps). a1s/a2s leave both unset.
# plan: comma list of <case>-<i|t>-s<seed> (i: serving's start frame of the case, t: text only; both are sent only
# the text after `Generated video:`).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1123; D=$P/t1123
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1123_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1123_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1123_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1123_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_PROMPT_REUSE=0 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
V=/home/sulphur/models/v1; A=/home/smarton/models/lightx2v-h3-turbo
LX=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; HF=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
export T1123_MYSTIC=/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors T1123_ADAPTER= T1123_KIND= T1123_ATT=dense
ALL=ex4-i-s42,ex4-t-s42,ex4-i-s43,ex4-t-s43,ex1-i-s42,ex1-t-s42,ex2-i-s42,ex2-t-s42,ex3-i-s42,ex3-t-s42
PLAN=$ALL; OPT=; LEAF=; FILE=
case $LABEL in
a1 | a1s) FILE=$V/v1n.safetensors; T1123_KIND=rig-lx; T1123_ADAPTER=$LX ;;
a2 | a2s) FILE=$V/v1nm025.safetensors; T1123_KIND=rig-lx; T1123_ADAPTER=$LX ;;
a3) FILE=$V/v1n.safetensors; T1123_KIND=rig-hf; T1123_ADAPTER=$HF ;;
a4) FILE=$V/v1nm025.safetensors; T1123_KIND=rig-hf; T1123_ADAPTER=$HF ;;
a5) T1123_KIND=rig-a5; T1123_ADAPTER=$LX; PLAN=ex4-i-s42,ex4-t-s42,ex4-i-s43,ex4-t-s43; OPT=ex1-i-s42,ex1-t-s42 ;;
lx) T1123_KIND=tree-lx; T1123_ADAPTER=$LX
  LEAF=$R/dit_cache/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ;;
t8) FILE=$V/v1t.safetensors; T1123_KIND=file
  LEAF=$R/dit_cache/minimax-h3/comfy_pruned_v1t_$(stat -Lc %s $FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ;;
*) echo "T1123_INPUT unknown label $LABEL"; exit 2 ;;
esac
case $T1123_KIND in rig-*) export TT_DIT_CACHE_DIR=$R/dit_cache_rig ;; *) export TT_DIT_CACHE_DIR=$R/dit_cache ;; esac
[ -z "$FILE" ] || export H3_TRANSFORMER_FILE=$FILE H3_TRANSFORMER_LAYOUT=comfy_pruned
case $LABEL in
a1s | a2s) T1123_ATT=served ;;   # H3_SOL_ATTN and MINIMAX_H3_LOWRES_STEPS stay unset: the tree's own defaults
*) export H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 ;;
esac
PLAN=${4:-$PLAN}; [ $# -ge 5 ] && OPT=$5
E=$TT_DIT_CACHE_DIR/minimax-h3
O=$R/out/$LABEL
export T1123_ROOT=$O T1123_LABEL=$LABEL T1123_CASES=$R/cases.json T1123_FRAMES=$R/frames T1123_PLAN=$PLAN T1123_OPT=$OPT
for f in $H3_TRANSFORMER_FILE $T1123_ADAPTER $T1123_MYSTIC $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1123_CASES $T1123_FRAMES/ex1-first.png $T1123_FRAMES/ex2-first.png $T1123_FRAMES/ex3-first.png $T1123_FRAMES/ex4-first.png $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1123_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1123_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1123 check ok: $LABEL on $SHA, build $BUILD, kind $T1123_KIND, plan $PLAN, optional ${OPT:-none}, file ${H3_TRANSFORMER_FILE:-base H3}, adapter ${T1123_ADAPTER:-none}, attention $T1123_ATT, H3_SOL_ATTN ${H3_SOL_ATTN-unset}"; exit 0; }
if [ "${T1123_CPU:-}" ]; then  # CPU only: a script of the task folder under the job's environment (no device opened)
  mkdir -p $R/tmp/cpu; cd $R/tmp/cpu && exec python -u $D/$T1123_CPU "$LABEL"
fi
DRIVER=$D/drive_t1123.py
if [ "${T1123_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1123_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1123_ROOT=$R/tmp/collect T1123_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1123) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1123' $DRIVER 2>/dev/null || { echo "T1123_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped
export HOME=$O/home T1123_DEADLINE=$((START + BUDGET - 40)) T1123_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1123_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" kind "$T1123_KIND" file "$H3_TRANSFORMER_FILE" adapter "$T1123_ADAPTER" attention "$T1123_ATT"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1123_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1123 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1123 $LABEL: ok"; exit 0; fi
  echo "T1123 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1123 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1123_PYTEST_FAIL $LABEL rc=$prc"; exit 6
