#!/bin/bash
# run1428.sh: task 1428's copy of t1321/run1321.sh (the data folder is /home/smarton/fasth3/data/t1428; the driver is
# t1428/drive_t1428.py, task 1321's driver with the 4 s clip of 107 frames added).
# run1428.sh <ltx-rt commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job: one model load, then the plan's start-picture clips (tokens ex4s-n<frames>-f<forwards>-a-s<seed>),
# each kept as lossless yuv420p frames, waveform, final latent rows and the start latent's sha256.
#   label hfs  HyperFlow 8 forwards as serving loads it (ltx_server/h3.py: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0; its
#              per-request MINIMAX_H3_PROMPT_KEYFRAMES=1 is the tree's default, so nothing is sent for it)
#   label hfo  HyperFlow 8 forwards with every speed default of ours off: the hfs switches and QKV, FF-up and SDPA matmuls
#              at HiFi4 (default HiFi2), VAE decoder matmuls at HiFi4 (default HiFi2), AdaLN precompute off, prompt reuse
#              off, step cache off (already off for an adapter), all-gather matmul mode accurate (already the default).
#              Left on: MINIMAX_H3_FOLD_NORM_WEIGHT (an exact fold the weight leaf was written with).
#   label lxs  LightX2V v1.3 4 forwards as serving loads it (the hfs switches)
# Set for every clip alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1428; D=$P/t1205
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1205_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1205_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1205_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1205_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1205_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
# the arm's switches by label suffix (after lx): h = as served for adapter modes (sulphur ltx_server/h3.py OFF_ENV)
case $LABEL in
# task 1428's two 'before' arms: a fix turned off by its own switch on the served tree
hfp*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=1 T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN ;;  # HyperFlow's old preset: 3 dense forwards, then sparse (before 81d383b479ef)
lxe16*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 H3_VAE_ENCODER_BF16=1 T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN ;;  # LightX2V as served but the bfloat16 VAE encoder (before 07d96d4d2f21)
lxh*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN ;;
lxb*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_MODE=balanced T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN,MINIMAX_H3_AGMM_MODE ;;  # as served, with tt-metal main's all-gather matmul mode
lxq*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN,MINIMAX_H3_QKV_MM_FIDELITY,MINIMAX_H3_AGMM_MODE,MINIMAX_H3_FF_UP_MM_FIDELITY,MINIMAX_H3_SDPA_MM_FIDELITY ;;  # as served, with the four matmul settings serving sets for 10Eros-Max V1 (its BASE_MATMUL_ENV)
hfs*|lxs*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN ;;
hfo*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_DECODER_MM_FIDELITY=HiFi4 MINIMAX_H3_PROMPT_REUSE=0 T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN,MINIMAX_H3_AGMM_MODE,MINIMAX_H3_QKV_MM_FIDELITY,MINIMAX_H3_FF_UP_MM_FIDELITY,MINIMAX_H3_SDPA_MM_FIDELITY,MINIMAX_H3_STEP_CACHE,MINIMAX_H3_ADALN_PRECOMPUTE,H3_VAE_DECODER_MM_FIDELITY,MINIMAX_H3_PROMPT_REUSE ;;
# bisect arms (RULE: O against S one group of our speed defaults at a time), each the hfs switches plus one group off:
hfv*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 H3_VAE_DECODER_MM_FIDELITY=HiFi4 T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN,H3_VAE_DECODER_MM_FIDELITY ;;  # VAE decoder matmuls HiFi4
hfm*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN,MINIMAX_H3_QKV_MM_FIDELITY,MINIMAX_H3_FF_UP_MM_FIDELITY,MINIMAX_H3_SDPA_MM_FIDELITY ;;  # transformer matmuls HiFi4
hfa*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 MINIMAX_H3_PROMPT_REUSE=0 T1205_SET=MINIMAX_H3_LOWRES_STEPS,H3_SOL_ATTN,MINIMAX_H3_AGMM_MODE,MINIMAX_H3_STEP_CACHE,MINIMAX_H3_ADALN_PRECOMPUTE,MINIMAX_H3_PROMPT_REUSE ;;  # all-gather matmul accurate, no step cache, no AdaLN precompute, no prompt reuse
lxd*) export T1205_SET= ;;  # the tree's defaults, no switch
*) echo "T1205_INPUT unknown label $LABEL"; exit 2 ;;
esac
A=/home/smarton/models/lightx2v-h3-turbo
DRIVER=$P/t1428/drive_t1428.py
case $LABEL in
hf*) export T1205_ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
lxh12*) export T1205_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors T1205_DIGEST=c3d4a2cf618e T1205_PRESET=none
  # adapter v1.2 (TT Console's file): the tree names no preset for it, and under the lxh switches (full attention) none is used
  LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16_c3d4a2cf618e_x1.0; DRIVER=$P/t1428/drive_t1428.py ;;
lx*) export T1205_ADAPTER=$A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
*) echo "T1205_INPUT unknown label $LABEL"; exit 2 ;;
esac
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32 (blx04 job 153 wrote it)
case $LABEL in lxe16*) ENC=$E ;; esac  # the bfloat16 encoder's leaf of this tree may not be there: the tree's loader then
# converts it and writes it into this task's own cache folder (seconds; the driver guards only transformer leaves)
LEAF=$E/$LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
case $LABEL in lxh12*)  # no v1.2 leaf: converting and writing it (63 G) does not fit one 600 s job (job 739), so the job
  # converts from the state premerge1321.sh merged on the CPU and writes no leaf (drive_t1321.py, T1321_MERGED)
  [ -e $LEAF ] || { export T1321_MERGED=$R/merged-v12; LEAF=$T1321_MERGED/merged.json; } ;;
esac
O=$R/out/$LABEL
export T1205_ROOT=$O T1205_LABEL=$LABEL T1205_CASES=$R/cases.json T1205_FRAME=$R/frames/ex4-first.png T1205_END=$R/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT=$OPT
for f in $T1205_ADAPTER $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC \
  $T1205_CASES $T1205_FRAME $T1205_END $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1205_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1205_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1205 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1205_ADAPTER:-none}, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN)|H3_VAE_DECODER|H3_VAE_ENCODER)' | sort | tr '\n' ' ')"; exit 0; }
if [ "${T1205_COLLECT:-}" = 2 ]; then  # CPU only: the driver's own reader of the merged state, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_reader.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1205_ROOT=$R/tmp/collect T1205_DEADLINE=0 $P/harness/bin/fasth3-cpu python -u -B -c '
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("drv1321", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
t = time.time(); state, meta = m._merged_state(sys.argv[2])
print("T1321 reader ok:", len(state), "tensors,", meta["merged"], "adapter targets,", round(time.time() - t, 1), "s")
' "$DRV" "${T1321_MERGED:?no merged state for this label}") || rc=$?
  rm -f $DRV; exit $rc
fi
if [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1205_ROOT=$R/tmp/collect T1205_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1205' $DRIVER 2>/dev/null || { echo "T1205_INPUT the driver $DRIVER is not ready"; exit 3; }
# Kernels: while our own cache is empty, seed it once from task 1200's cache of the same build and the same
# TT_METAL_HOME (a reflink copy; one device job runs at a time, so nobody writes it now).
S=/home/smarton/fasth3/data/t1200/jit-ours
if [ -z "$(find $TT_METAL_CACHE -type f -print -quit)" ] && [ -n "$(find $S -type f -print -quit 2>/dev/null)" ]; then
  cp -a --reflink=auto $S/. $TT_METAL_CACHE/ && echo "T1205 kernels seeded from $S: $(find $TT_METAL_CACHE -type f | wc -l) files"
fi
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1205_COMMIT=$want
export HOME=$O/home T1205_DEADLINE=$((START + BUDGET - 40)) T1205_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1205_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" adapter "$T1205_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|PROMPT)|H3_VAE_DECODER|H3_VAE_ENCODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1205 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1205 $LABEL: ok"; exit 0; fi
  echo "T1205 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1205 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1205 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1205_PYTEST_FAIL $LABEL rc=$prc"; exit 6
