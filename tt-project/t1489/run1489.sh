#!/bin/bash
# run1489.sh <commit> <label> <budget s, at most 570>|check
# Task 1489: ONE blx04 broker job that runs the tree's own device test test_flash_end_to_end[4x8-fl2va-6fwd-10s]
# from a tree copy (/home/smarton/fasth3/data/t1489/tree-<sha12>, made by prep1489.sh) laid over task 1442's build.
# Inputs, the weight caches and the JIT kernel cache stay task 1444's (/home/smarton/fasth3/data/t1444); the log and
# the verdict (e2e.json, with the sha256 of the clip the test wrote) go to /home/smarton/fasth3/data/t1489/out/<label>.
# The environment is t1463/run1463.sh's (serving's worker defaults: MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1).
# T1489_COLLECT=1: CPU only, the test id must collect with the test's own mesh parameters.
# exit: 0 a verdict is recorded (passed or not: e2e.json), 7 stopped by a signal (resumable), 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1444; Q=/home/smarton/fasth3/data/t1489
B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null); JIT=$R/jit
[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] || { echo "T1489_INPUT task 1442's build is not finished clean"; exit 3; }
W=$Q/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1489_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1489_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1489_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1489_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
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
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_ALLOW_DOWNLOAD
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash
E=$TT_DIT_CACHE_DIR/minimax-h3
F=$MINIMAX_H3_FLASH_PATH/fl2va_bf16
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
LEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
TEST=$W/models/tt_dit/tests/models/minimax_h3/test_pipeline_flash_minimax_h3.py; TESTK=${4:-${T1489_TESTK:-4x8-fl2va-6fwd-10s}}  # the id's first part is NOTSET with no device and blackhole on blx04
O=$Q/out/$LABEL
for f in $TEST $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/text_encoder \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $ENC $TT_METAL_CACHE $R/jit.copied; do
  [ -e "$f" ] || { echo "T1489_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1489_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
if [ "${T1489_COLLECT:-}" = 1 ]; then  # CPU only: no device opened
  out=$(cd $R/tmp && python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$TEST" -k "$TESTK" 2>&1); echo "$out" | tail -4
  n=$(echo "$out" | grep -c "test_flash_end_to_end\[[A-Za-z]*-$TESTK\]")
  [ "$n" != 1 ] || { echo "T1489 collect ok: $(echo "$out" | grep -o "test_flash_end_to_end\[[A-Za-z]*-$TESTK\]")"; exit 0; }
  echo "T1489_INPUT -k $TESTK collects $n tests, not 1"; exit 3
fi
[ "$BUDGET" != check ] || { echo "T1489 check ok: $LABEL on $SHA, build $BUILD, flash leaf $DIG"; exit 0; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
export HOME=$O/home; JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
MP4=$O/home/h3_flash_artifacts/fl2va_flash_1344x768_10s_6fwd.mp4; rm -f $MP4 $O/prc
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$JOB" cache "$TT_DIT_CACHE_DIR"
run() {
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$TEST" -k "$TESTK" 2>&1 | tee run.last.log | tee -a run.log
  echo ${PIPESTATUS[0]} > $O/prc
}
# A signal (a preempt, the broker's limit) ends our own processes by pid, then the job: resumable.
tree() { local c; for c in $(cat /proc/$1/task/$1/children 2>/dev/null); do tree $c; done; echo $1; }
child=; stop=0
trap 'stop=1; [ -z "$child" ] || kill -TERM $(tree $child) 2>/dev/null' TERM INT
run & child=$!
wait $child; while kill -0 $child 2>/dev/null; do wait $child; done
[ $stop = 0 ] || { echo "T1489 $LABEL: stopped by a signal: resumable"; exit 7; }
prc=$(cat $O/prc 2>/dev/null || echo 99)
line=$(grep -aE '^=+ .*(passed|failed|error|skipped).* in [0-9.]+s' run.last.log | tail -1 | tr -d '"\\')
if [ $prc = 0 ] && echo "$line" | grep -q '1 passed' && ! echo "$line" | grep -qE 'failed|error|skipped'; then v=passed
elif [ $prc = 0 ] && echo "$line" | grep -q skipped; then v=skipped
elif [ $prc = 1 ]; then v=failed
elif [ $prc = 124 ]; then v="not ended in $((left - 5)) s"
else v="error (pytest rc $prc)"; fi
tid=$(grep -ao 'test_flash_end_to_end\[[A-Za-z0-9x-]*\]' run.last.log | head -1)
sum=; [ ! -e $MP4 ] || sum=$(sha256sum $MP4 | cut -d' ' -f1)
printf '{"test": "%s", "tree": "%s", "job": "%s", "verdict": "%s", "pytest_rc": %s, "summary": "%s", "job_seconds": %s, "clip_sha256": "%s", "clip": "%s", "log": "%s"}\n' \
  "${tid:-no test id in the log (-k $TESTK)}" "$want" "$JOB" "$v" "$prc" "$line" "$(($(date +%s) - START))" "$sum" "$MP4" "$O/run.last.log" > $O/e2e.json
echo "T1489 $LABEL: the device test $v ($line) clip sha256 ${sum:-none}"
exit 0
