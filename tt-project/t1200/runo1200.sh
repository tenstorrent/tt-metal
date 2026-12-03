#!/bin/bash
# runo1200.sh <ltx-rt commit> <budget s, at most 570>|check <variant>
# Task #1200: one blx04 broker job of today's ltx-rt head with Sulphur 3's folder copy + HyperFlow (8 forwards,
# hedgehog start frame ex4, 1344x768, 10 s), from job 226's start noise at seed 44 (the driver refuses another).
# Made from task #1186's runo1186.sh (job 343); the T1140_ names are the driver copy's own (drive_ours1200.py).
# Variants (label s3hf.<variant>, arm <variant>; RULE.txt 2, 3 and 6):
#   lm   like tt-metal main wherever our tree has a switch: MINIMAX_H3_DYNAMIC_LENGTH=1, MINIMAX_H3_AGMM_MODE=balanced,
#        the to_qkv / FF-up / SDPA matmuls hifi2, H3_VAE_DECODER_MM_FIDELITY unset (the decoder's own HiFi2), step cache
#        off, AdaLN precompute off, H3_VAE_ENCODER_BF16=1; the request's H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0
#   f1   lm with MINIMAX_H3_DYNAMIC_LENGTH=0 (the bucketed, padded path, as job 343)
#   f2   lm with MINIMAX_H3_AGMM_MODE=accurate (as job 343)
#   f3   lm with the four matmul fidelities at job 343's values (the three hifi4, the VAE decoder HiFi4)
#   d42  job 343's switches (every switchable change of ours off) at seed 42: the second seed's leg
# The transformer leaf is the one tt-metal main wrote for this task (a link in dit_cache-ours-s3hf, made by
# chain1200.sh): it is only read. A miss raises in the driver: nothing is converted or written.
# Set as in runo1186.sh: LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
# exit: 0 the clip is kept, 7 stopped by the clock or a signal, 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; BUDGET=${2:-570}; VAR=${3:?variant}; LABEL=s3hf.$VAR; OPT=
DYN=1; AGMM=balanced; FID=hifi2; VAEDEC=; PLAN=ex4s-10-f8-$VAR-s44
case $VAR in
  lm) ;;
  f1) DYN=0 ;;
  f2) AGMM=accurate ;;
  f3) FID=hifi4; VAEDEC=HiFi4 ;;
  d42) DYN=0; AGMM=accurate; FID=hifi4; VAEDEC=HiFi4; PLAN=ex4s-10-f8-d42-s42 ;;
  *) echo "T1140_INPUT no variant '$VAR'"; exit 2 ;;
esac
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1200; D=$P/t1200
B=$P/worktrees/t1140-land; BUILD=$(cat $D/COMMIT.build)
W=$R/tree-${SHA:0:12}
JIT=$R/jit-ours
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1140_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1140_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1140_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1140_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=$DYN LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache-ours-s3hf H3_VAE_ENCODER_BF16=1
A=/home/smarton/models/lightx2v-h3-turbo
MODEL=${LABEL%%.*}; VARIANT=${LABEL#*.}
OWN=  # never 1 here: the transformer leaf is main's, read through a link, and must exist
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/sulphur-3/h3-layout T1140_ADAPTER=$A/minimax_h3_hyperflow_8step_v1.0.safetensors
LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
export T1140_OWN_LEAF=$OWN
export MINIMAX_H3_AGMM_MODE=$AGMM MINIMAX_H3_QKV_MM_FIDELITY=$FID MINIMAX_H3_FF_UP_MM_FIDELITY=$FID \
  MINIMAX_H3_SDPA_MM_FIDELITY=$FID MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0
[ -z "$VAEDEC" ] || export H3_VAE_DECODER_MM_FIDELITY=$VAEDEC
export T1140_LOAD_KEYS="MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_STEP_CACHE MINIMAX_H3_ADALN_PRECOMPUTE"
export T1140_ARMS="{\"$VAR\": {\"env\": {\"H3_SOL_ATTN\": \"0\", \"MINIMAX_H3_LOWRES_STEPS\": \"0\"}, \"sinks\": null}}"
E=$TT_DIT_CACHE_DIR/minimax-h3
LEAFDIR=$E/$LEAF; LEAF=$LEAFDIR/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
NEED=$LEAF; [ -z "$OWN" ] || NEED=
[ "${T1140_COLLECT:-}" != 1 ] || NEED=  # the CPU-only collect needs no leaf
O=$R/out/$LABEL
export T1140_ROOT=$O T1140_LABEL=$LABEL T1140_CASES=$R/cases.json T1140_FRAME=$R/frames/ex4-first.png T1140_PLAN=$PLAN T1140_OPT=$OPT
for f in $H3_TRANSFORMER_FILE $T1140_ADAPTER $NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
  $T1140_CASES $T1140_FRAME $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1140_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1140_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1140 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, adapter ${T1140_ADAPTER:-none}, file ${H3_TRANSFORMER_FILE:-none}, model folder $MINIMAX_H3_MODEL_PATH, transformer leaf $([ -e $LEAF ] && echo converted || echo missing), load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(DYNAMIC|AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER|H3_VAE_ENCODER)' | sort | tr '\n' ' ')"; exit 0; }
DRIVER=$D/drive_ours1200.py
if [ "${T1140_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1140_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1140_ROOT=$R/tmp/collect T1140_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1140) || rc=$?
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1140' $DRIVER 2>/dev/null || { echo "T1140_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1140_COMMIT=$want
export HOME=$O/home T1140_DEADLINE=$((START + BUDGET - 30)) T1140_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1140_JOB" cache "$TT_DIT_CACHE_DIR" model_path "$MINIMAX_H3_MODEL_PATH" file "${H3_TRANSFORMER_FILE:-}" leaf "$([ -e $LEAF ] && echo converted || echo missing)" plan "$PLAN" opt "$OPT" adapter "$T1140_ADAPTER" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(DYNAMIC|AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES)|H3_VAE_DECODER|H3_VAE_ENCODER)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1140_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1140 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
rm -f $DRV
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1140 $LABEL: ok"; exit 0; fi
  echo "T1140 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1140 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
fi
# pytest's own timeout cutting the one test is out of time too (new kernels compiled long; they stay in $JIT)
if grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1140 $LABEL: cut by pytest's timeout (rc $prc): resumable"; exit 7
fi
echo "T1140_PYTEST_FAIL $LABEL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus' run.last.log | head -1 | cut -c1-300)"; exit 6
