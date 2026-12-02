#!/bin/bash
# run1168.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# Task #1168's copy of t1150/run1150.sh: the data folder is /home/smarton/fasth3/data/t1168, the driver is task #1150's,
# unchanged (tt-project/t1150/drive_t1150.py, hence the T1150_* names), and one variant is new: oqx = to_qkv and ring
# attention off together (MINIMAX_H3_QKV_MM_FIDELITY=hifi2 and MINIMAX_H3_SDPA_MM_FIDELITY=hifi2; matmul mode and FF-up
# named at their speed values).
# One blx04 broker job of task #1168: one model load, then the plan's clips (drive_t1150.py: tokens
# <alley|ex4|ex4s>-<6|10>-f<forwards>-<arm>-s<seed>), each kept as lossless yuv420p frames + waveform (export: post1150.py).
#   label   weights (a label is <model>[.<variant>]; the variant names load-time settings, its clips go to out/<label>)
#   v1t     the served low-step ErosMax file (mode h3-10eros-max): /home/sulphur/models/v1/v1t.safetensors, layout comfy_pruned
#   v1tm025 ErosMax + Mystic 0.25 as served (mode h3-10eros-max-mystic): /home/sulphur/models/v1/v1tm025.safetensors
#   variant (load-time; the four ComfyUI-layout speed defaults of user order 2483, read when the model is built):
#           none = the four on, the tree's default for a comfy_pruned file and what serving runs (nothing set);
#           b = the four off: MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_QKV_MM_FIDELITY=hifi2,
#           MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2, MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 (serving's BASE_MATMUL_ENV);
#           one off, the other three named on (the split, one job each): og matmul mode accurate, oq to_qkv HiFi2,
#           of FF-up HiFi2, ox ring attention HiFi2.
# As served now: full attention, H3_SOL_ATTN=0 in the worker's env (so here at load), with the mode's other worker
# switches (Mystic: H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160). T1150_LOAD_KEYS tells
# the driver which request switches the load holds. Set here for every arm alike: MINIMAX_H3_DYNAMIC_LENGTH=0
# (serving's worker default), LTX_TRACED=1 (serving's env; the pipeline does not read it),
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
# Clips added to a label's jobs, those already in blx04's line too (the 09:15 PST 12-02 update: the 4-forward clips ride
# the split's all-on and all-off jobs): extra-<label>.plan joins the plan, extra-<label>.opt the optional plan. The
# job's log names both as it ran them (plan=, opt=).
X=/home/smarton/fasth3/tt-metal/tt-project/t1168
[ ! -s "$X/extra-$LABEL.plan" ] || PLAN=$PLAN,$(tr -d ' \n' < "$X/extra-$LABEL.plan")
[ ! -s "$X/extra-$LABEL.opt" ] || OPT=${OPT:+$OPT,}$(tr -d ' \n' < "$X/extra-$LABEL.opt")
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1168; D=$P/t1150
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build); JIT=$R/jit
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1150_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1150_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1150_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1150_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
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
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
TURBO=/home/sulphur/models/v1/v1t.safetensors; MYSTIC=/home/sulphur/models/v1/v1tm025.safetensors
export T1150_ADAPTER=
MODEL=${LABEL%%.*}; VARIANT=; [ "$MODEL" = "$LABEL" ] || VARIANT=${LABEL#*.}
export T1150_LOAD_KEYS=
# no low-res first stage in any arm (the 09:15 PST 12-02 update: full attention, H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0);
# serving sets the same on ErosMax's 10 s 4-forward text job, the only cell with a low-res default (LOWRES_DEFAULTS)
export MINIMAX_H3_LOWRES_STEPS=0
case $MODEL in
v1t) export H3_TRANSFORMER_FILE=$TURBO H3_TRANSFORMER_LAYOUT=comfy_pruned H3_SOL_ATTN=0
  T1150_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_LOWRES_STEPS"
  LEAF=comfy_pruned_v1t_$(stat -Lc %s $TURBO 2>/dev/null)_resident_adaln ;;
v1tm025) export H3_TRANSFORMER_FILE=$MYSTIC H3_TRANSFORMER_LAYOUT=comfy_pruned
  export H3_SOL_ATTN=0 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160
  T1150_LOAD_KEYS="H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS MINIMAX_H3_LOWRES_STEPS"
  LEAF=comfy_pruned_v1tm025_$(stat -Lc %s $MYSTIC 2>/dev/null)_resident_adaln ;;
*) echo "T1150_INPUT unknown label $LABEL"; exit 2 ;;
esac
case $VARIANT in
'') ;;
b)  # the four off (serving's BASE_MATMUL_ENV values)
  export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2
  T1150_LOAD_KEYS="$T1150_LOAD_KEYS MINIMAX_H3_SDPA_MM_FIDELITY" ;;
og|oq|of|ox|oqx)  # the four named at load with one of them off (order 2483: off one at a time)
  export MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_QKV_MM_FIDELITY=lofi MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
  [ $VARIANT != og ] || export MINIMAX_H3_AGMM_MODE=accurate
  [ $VARIANT != oq ] || export MINIMAX_H3_QKV_MM_FIDELITY=hifi2
  [ $VARIANT != oqx ] || export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2
  [ $VARIANT != of ] || export MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2
  [ $VARIANT != ox ] || export MINIMAX_H3_SDPA_MM_FIDELITY=hifi2
  T1150_LOAD_KEYS="$T1150_LOAD_KEYS MINIMAX_H3_SDPA_MM_FIDELITY" ;;
*) echo "T1150_INPUT unknown variant $VARIANT of $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1150_ROOT=$O T1150_LABEL=$LABEL T1150_CASES=$R/cases.json T1150_FRAME=$R/frames/ex4-first.png T1150_PLAN=$PLAN T1150_OPT=$OPT
for f in $H3_TRANSFORMER_FILE $T1150_ADAPTER $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1150_CASES $T1150_FRAME $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1150_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1150_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1150 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1150_ADAPTER:-none}, file ${H3_TRANSFORMER_FILE:-none}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1150.py
if [ "${T1150_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1150_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1150_ROOT=$R/tmp/collect T1150_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1150) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1150' $DRIVER 2>/dev/null || { echo "T1150_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1150_DEADLINE=$((START + BUDGET - 40)) T1150_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1150_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" adapter "$T1150_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1150_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1150 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1150 $LABEL: ok"; exit 0; fi
  echo "T1150 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1150 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1150_PYTEST_FAIL $LABEL rc=$prc"; exit 6
