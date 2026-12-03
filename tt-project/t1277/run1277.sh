#!/bin/bash
# run1277.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# Task #1277 copy of t1143/run1143.sh: same job, the still-camera case. Own data root (out, tmp, kernel cache jit-tip, cases.json)
# under data/t1277; the tree copy, the weight leaves and the start-frame file are read from data/t1143 (S), nothing is built.
# One blx04 broker job of task #1143: one model load, then the plan's clips (drive_t1277.py: tokens
# <alley|ex4|ex4s>-<6|10>-f<forwards>-<arm>-s<seed>), each kept as lossless yuv420p frames + waveform (export: post1143.py).
#   label   weights (a label is <model>[.<variant>]; the variant names load-time settings, its clips go to out/<label>)
#   v1n     ErosMax full as served (mode h3-10eros-max-nt): /home/sulphur/models/v1/v1n.safetensors, layout comfy_pruned
#   v1nm025 Mystic full as served (mode h3-10eros-max-mystic-nt): /home/sulphur/models/v1/v1nm025.safetensors, same layout
#   h3      the plain H3 transformer (no file)
#   variant (load-time): d = our speed defaults disabled: MINIMAX_H3_AGMM_MODE=accurate, QKV / FF-up / SDPA matmuls
#           HiFi2 (what base H3 runs on Blackhole; a comfy_pruned file defaults to LoFi and balanced), step cache off,
#           AdaLN precompute off. d with one default put back (the bisect, one job each): dg AGMM mode, dq to_qkv
#           fidelity, df FF-up fidelity, dx ring SDPA fidelity. The four defaults on with one off (order 2483, one
#           job each): og AGMM mode accurate, oq to_qkv HiFi2, of FF-up HiFi2, ox ring SDPA HiFi2; all four are named
#           at load, so the arm is the same on a tree with and without the fix of this task.
#           t = no load-time switch: the default path of a later head (the landing head of the fix), its clips kept
#           apart in out/<model>.t from the same clips of the tree before it.
# As served: no Sol, low-res, step-cache, fidelity or prompt-reuse switch is set at load (T1143_LOAD_KEYS tells the
# driver which request switches the load holds); an arm sets its own on its request only. Set here for every arm
# alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1 (serving's env; the pipeline does not
# read it), MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1277; S=/home/smarton/fasth3/data/t1143; D=$P/t1277
# label.<label> here gives a job already queued to another label, once (the FastH3 cap of 8 waiting jobs left job 152 as
# our only place when jobs 143 and 144 failed on a driver line): line 1 the label, line 2 the plan, line 3 the optional
# plan or -, line 4 (optional) the 40-char commit of the tree copy it renders instead of the queued one. Read at job
# start and renamed, so the next job of <label> runs its own; a check never reads it.
if [ -s "$D/label.$LABEL" ] && [ "$BUDGET" != check ]; then
  NL=$(sed -n 1p "$D/label.$LABEL" | tr -d ' '); NP=$(sed -n 2p "$D/label.$LABEL" | tr -d ' '); NO=$(sed -n 3p "$D/label.$LABEL" | tr -d ' ')
  NS=$(sed -n 4p "$D/label.$LABEL" | tr -d ' ')
  [ -n "$NL" ] && [ -n "$NP" ] || { echo "T1143_INPUT label.$LABEL needs a label on line 1 and a plan on line 2"; exit 2; }
  [ -z "$NS" ] || { [ ${#NS} = 40 ] || { echo "T1143_INPUT label.$LABEL line 4 is no 40-char commit"; exit 2; }; SHA=$NS; }
  mv "$D/label.$LABEL" "$D/label.$LABEL.used-${TT_DEVICE_MCP_JOB_TAG%%-*}"
  echo "T1143 label.$LABEL gives this queued job of $LABEL to $NL on ${SHA:0:12}: $NP | ${NO:-none}"
  LABEL=$NL; PLAN=$NP; OPT=$NO; [ "$OPT" != - ] || OPT=
fi
# plan.<label> here replaces the plan of a job already queued, so it keeps its place (the update of 00:25 PST 12-02 added the
# prompt-format clips): line 1 the plan, line 2 the optional plan or -. Read at job start; kept clips are skipped as ever.
if [ -s "$D/plan.$LABEL" ]; then
  PLAN=$(sed -n 1p "$D/plan.$LABEL" | tr -d ' '); OPT=$(sed -n 2p "$D/plan.$LABEL" | tr -d ' '); [ "$OPT" != - ] || OPT=
  [ -n "$PLAN" ] || { echo "T1143_INPUT plan.$LABEL has no plan on line 1"; exit 2; }
  echo "T1143 plan.$LABEL replaces the queued plan: $PLAN | ${OPT:-none}"
fi
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build); JIT=$R/jit
W=$S/tree-${SHA:0:12}
# A tree copy with a BUILD.wt file runs on the build worktree that file names (task #1140's build of the ltx-rt tip
# after the weekly main merge 0a817e50a13a; its build commit: t1140/COMMIT.build), with a kernel cache of its own (jit-tip).
if [ -s $W/BUILD.wt ]; then B=$(cat $W/BUILD.wt); BUILD=$(cat $P/t1140/COMMIT.build 2>/dev/null); JIT=$R/jit-tip; mkdir -p $JIT
  [ -n "$BUILD" ] && [ -d "$B" ] || { echo "T1143_INPUT no recorded build for $B"; exit 3; }; fi
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1143_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1143_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1143_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1143_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$S/dit_cache
RAW=/home/sulphur/models/v1/v1n.safetensors; MYSTIC=/home/sulphur/models/v1/v1nm025.safetensors
export T1143_ADAPTER=
MODEL=${LABEL%%.*}; VARIANT=; [ "$MODEL" = "$LABEL" ] || VARIANT=${LABEL#*.}
export T1143_LOAD_KEYS=
case $MODEL in
v1n) export H3_TRANSFORMER_FILE=$RAW H3_TRANSFORMER_LAYOUT=comfy_pruned
  LEAF=comfy_pruned_v1n_$(stat -Lc %s $RAW 2>/dev/null)_resident_adaln ;;
v1nm025) export H3_TRANSFORMER_FILE=$MYSTIC H3_TRANSFORMER_LAYOUT=comfy_pruned
  LEAF=comfy_pruned_v1nm025_$(stat -Lc %s $MYSTIC 2>/dev/null)_resident_adaln ;;
h3) LEAF=transformer_resident_adaln ;;
*) echo "T1143_INPUT unknown label $LABEL"; exit 2 ;;
esac
case $VARIANT in
''|t) ;;
d|dg|dq|df|dx)
  [ $VARIANT = dg ] || export MINIMAX_H3_AGMM_MODE=accurate
  [ $VARIANT = dq ] || export MINIMAX_H3_QKV_MM_FIDELITY=HiFi2
  [ $VARIANT = df ] || export MINIMAX_H3_FF_UP_MM_FIDELITY=HiFi2
  [ $VARIANT = dx ] || { export MINIMAX_H3_SDPA_MM_FIDELITY=HiFi2; T1143_LOAD_KEYS="$T1143_LOAD_KEYS MINIMAX_H3_SDPA_MM_FIDELITY"; }
  export MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0
  T1143_LOAD_KEYS="$T1143_LOAD_KEYS MINIMAX_H3_STEP_CACHE MINIMAX_H3_ADALN_PRECOMPUTE" ;;
og|oq|of|ox)  # the four speed defaults named at load with one of them off (order 2483: off one at a time)
  export MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_QKV_MM_FIDELITY=LoFi MINIMAX_H3_FF_UP_MM_FIDELITY=LoFi MINIMAX_H3_SDPA_MM_FIDELITY=LoFi
  [ $VARIANT != og ] || export MINIMAX_H3_AGMM_MODE=accurate
  [ $VARIANT != oq ] || export MINIMAX_H3_QKV_MM_FIDELITY=HiFi2
  [ $VARIANT != of ] || export MINIMAX_H3_FF_UP_MM_FIDELITY=HiFi2
  [ $VARIANT != ox ] || export MINIMAX_H3_SDPA_MM_FIDELITY=HiFi2
  T1143_LOAD_KEYS="$T1143_LOAD_KEYS MINIMAX_H3_SDPA_MM_FIDELITY" ;;
*) echo "T1143_INPUT unknown variant $VARIANT of $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1143_ROOT=$O T1143_LABEL=$LABEL T1143_CASES=$R/cases.json T1143_FRAME=$S/frames/ex4-first.png T1143_PLAN=$PLAN T1143_OPT=$OPT
for f in $H3_TRANSFORMER_FILE $T1143_ADAPTER $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1143_CASES $T1143_FRAME $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1143_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1143_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1143 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1143_ADAPTER:-none}, file ${H3_TRANSFORMER_FILE:-none}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_t1277.py
if [ "${T1143_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1277_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1143_ROOT=$R/tmp/collect T1143_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1143) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1143' $DRIVER 2>/dev/null || { echo "T1143_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export HOME=$O/home T1143_DEADLINE=$((START + BUDGET - 40)) T1143_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1143_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" adapter "$T1143_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1277_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1143 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1143 $LABEL: ok"; exit 0; fi
  echo "T1143 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1143 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
echo "T1143_PYTEST_FAIL $LABEL rc=$prc"; exit 6
