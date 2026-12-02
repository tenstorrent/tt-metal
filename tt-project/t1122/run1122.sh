#!/bin/bash
# run1122.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1122: one model load, then the plan's clips (drive_t1122.py: tokens
# <c4|ex4>-<6|10>-f<forwards>-<arm>-s<seed>), each kept as lossless yuv420p frames + waveform (export: post1122.py).
#   label   weights (a label is <model>[.<variant>]; the variant names load-time settings, its clips go to out/<label>)
#   hf, lx  the HyperFlow 8-forward and the LightX2V 4-forward adapter over the plain H3 transformer
#   v1t     the served 10Eros-Max Turbo file (/home/sulphur/models/v1/v1t.safetensors, layout comfy_pruned)
#   v1tm025 the served Mystic 0.25 file (/home/sulphur/models/v1/v1tm025.safetensors), loaded with serving's worker
#           switches for h3-10eros-max-mystic (ltx-server h3.py SOL_ENV at release 6c2e4e1e): H3_SOL_ATTN=1,
#           H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160
#   variant (load-time, the update of 22:36 PST 12-01, arm d): the exact-math arm of tasks 1059/1060 plus no AdaLN
#           precompute:  d   MINIMAX_H3_AGMM_MODE=accurate, QKV / FF-up / SDPA matmuls hifi4, step cache off,
#                            AdaLN precompute off, VAE decoder matmuls HiFi4
#           and d with one of them back at the served setting: dm the four transformer matmul switches, ds the step
#           cache, da the AdaLN precompute, dv the VAE decoder fidelity
# As served: no Sol, low-res, step-cache, fidelity or prompt-reuse switch is set at load or by default but the ones
# named above (T1122_LOAD_KEYS tells the driver which request switches the load holds); an arm sets its own on its
# request only. Set here for every arm alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default),
# LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1122; D=$P/t1122
# plan.<label> here replaces the plan of a job already queued, so it keeps its place (the update of 00:25 PST 12-02 added the
# prompt-format clips): line 1 the plan, line 2 the optional plan or -. Read at job start; kept clips are skipped as ever.
if [ -s "$D/plan.$LABEL" ]; then
  PLAN=$(sed -n 1p "$D/plan.$LABEL" | tr -d ' '); OPT=$(sed -n 2p "$D/plan.$LABEL" | tr -d ' '); [ "$OPT" != - ] || OPT=
  [ -n "$PLAN" ] || { echo "T1122_INPUT plan.$LABEL has no plan on line 1"; exit 2; }
  echo "T1122 plan.$LABEL replaces the queued plan: $PLAN | ${OPT:-none}"
fi
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1122_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1122_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1122_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1122_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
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
A=/home/smarton/models/lightx2v-h3-turbo; export T1122_ADAPTER=
MODEL=${LABEL%%.*}; VARIANT=; [ "$MODEL" = "$LABEL" ] || VARIANT=${LABEL#*.}
export T1122_LOAD_KEYS=
case $MODEL in
v1t) export H3_TRANSFORMER_FILE=$TURBO H3_TRANSFORMER_LAYOUT=comfy_pruned
  LEAF=comfy_pruned_v1t_$(stat -Lc %s $TURBO 2>/dev/null)_resident_adaln ;;
v1tm025) export H3_TRANSFORMER_FILE=$MYSTIC H3_TRANSFORMER_LAYOUT=comfy_pruned
  export H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160
  T1122_LOAD_KEYS="H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS"
  LEAF=comfy_pruned_v1tm025_$(stat -Lc %s $MYSTIC 2>/dev/null)_resident_adaln ;;
hf) export T1122_ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
lx) export T1122_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
*) echo "T1122_INPUT unknown label $LABEL"; exit 2 ;;
esac
case $VARIANT in
'') ;;
d|dm|ds|da|dv)
  [ $VARIANT = dm ] || { export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 \
    MINIMAX_H3_SDPA_MM_FIDELITY=hifi4; T1122_LOAD_KEYS="$T1122_LOAD_KEYS MINIMAX_H3_SDPA_MM_FIDELITY"; }
  [ $VARIANT = ds ] || { export MINIMAX_H3_STEP_CACHE=0; T1122_LOAD_KEYS="$T1122_LOAD_KEYS MINIMAX_H3_STEP_CACHE"; }
  [ $VARIANT = da ] || { export MINIMAX_H3_ADALN_PRECOMPUTE=0; T1122_LOAD_KEYS="$T1122_LOAD_KEYS MINIMAX_H3_ADALN_PRECOMPUTE"; }
  [ $VARIANT = dv ] || export H3_VAE_DECODER_MM_FIDELITY=HiFi4 ;;
*) echo "T1122_INPUT unknown variant $VARIANT of $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1122_ROOT=$O T1122_LABEL=$LABEL T1122_CASES=$R/cases.json T1122_FRAME=$R/frames/ex4-first.png T1122_PLAN=$PLAN T1122_OPT=$OPT
for f in $H3_TRANSFORMER_FILE $T1122_ADAPTER $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1122_CASES $T1122_FRAME $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1122_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1122_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1122 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1122_ADAPTER:-none}, file ${H3_TRANSFORMER_FILE:-none}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1122.py
if [ "${T1122_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1122_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1122_ROOT=$R/tmp/collect T1122_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1122) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1122' $DRIVER 2>/dev/null || { echo "T1122_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1122_DEADLINE=$((START + BUDGET - 40)) T1122_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1122_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" adapter "$T1122_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1122_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1122 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1122 $LABEL: ok"; exit 0; fi
  echo "T1122 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1122 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1122_PYTEST_FAIL $LABEL rc=$prc"; exit 6
