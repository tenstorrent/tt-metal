#!/bin/bash
# run1456w.sh: task 1463's copy of t1456/run1456.sh (itself t1444/run1444.sh): one arm of HyperFlow Flash from a tree
# copy laid over task 1442's build (worktrees/t1442-build). Trees: /home/smarton/fasth3/data/t1444/tree-<sha12> (the
# land head) or /home/smarton/fasth3/data/t1456/tree-<sha12> (arm M-host's scratch commit). Inputs, caches and JIT
# stay task 1444's; clips and records go to /home/smarton/fasth3/data/t1456/out/<label>. Called by job1456w.sh.
# run1456w.sh <commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One model load, then the plan's clips (drive_flash1463.py). Every label runs as served: serving's load keys
# MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0, everything else the tree's default.
#   label mdev*    arm M-dev / M-dev2: the land head (two-time mix on the device), then the embedding read-back
#   label mhost*   arm M-host: the scratch commit (two-time mix on the host in float64)
#   label flashw*  the swaps: the 8-step HyperFlow built first, then the driver swaps the live pipeline to Flash and
#                  back (adopt, release), with the read-back of the HyperFlow's own two-time embedding
#   label flashx*  the file swap: the served single-file model built first (built and loaded only, never rendered),
#                  to Flash, back and to Flash again; its cache is /home/smarton/fasth3/data/t1456/dit_cache
#   label e2e*     the tree's own device test test_flash_end_to_end[4x8-fl2va-6fwd-10s] as it is (verdict: e2e.json)
# Set for every clip alike: MINIMAX_H3_DYNAMIC_LENGTH=0 (serving's worker default), LTX_TRACED=1,
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
case ${2:-} in flashw[0-9]|flashw[0-9][0-9]) ;; *) echo "T1205_INPUT label ${2:-none} refused: task 1456's copy runs only the swap arm flashw<k>"; exit 2 ;; esac
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1444; Q=/home/smarton/fasth3/data/t1456; D=$P/t1456
B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null); JIT=$R/jit
[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] || { echo "T1205_INPUT task 1442's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}; [ -e $W/COMMIT ] || W=$Q/tree-${SHA:0:12}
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
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_ALLOW_DOWNLOAD
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash
case $LABEL in
mdev*|mhost*|flashw*|flashx*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 ;;
e2e*) ;;  # the tree's own device test: the tree's defaults
*) echo "T1205_INPUT unknown label $LABEL"; exit 2 ;;
esac
# the read-back: after the clips of arm M-dev; arm M-dev2 (mdevb*) is the clip alone; a swap arm sets T1463_READBACK itself
case $LABEL in mdevb*) unset T1463_READBACK T1463_HOST64 ;; mdev*) export T1463_READBACK=1 T1463_HOST64=$Q/embed_host64.pt ;;
flashw*) export T1463_READBACK=hyperflow; unset T1463_HOST64 ;; *) unset T1463_READBACK T1463_HOST64 ;; esac
unset T1463_FILE T1463_FILE_LAYOUT T1463_TURBO_ADAPTER
case $LABEL in  # which model the job builds first
flashw*) export T1205_FIRST=hyperflow T1463_TURBO_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors ;;
flashx*) export T1205_FIRST=file T1463_FILE=/home/sulphur/models/v1/v1t.safetensors T1463_FILE_LAYOUT=comfy_pruned TT_DIT_CACHE_DIR=$Q/dit_cache ;;
*) unset T1205_FIRST ;;
esac
DRIVER=$P/t1463/drive_flash1463.py
export T1205_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
F=$MINIMAX_H3_FLASH_PATH/fl2va_bf16
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
LEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
HLEAF=$E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
TEST=$W/models/tt_dit/tests/models/minimax_h3/test_pipeline_flash_minimax_h3.py; TESTK='4x8-fl2va-6fwd-10s'  # the id's first part is NOTSET with no device and blackhole on blx04 (job 767 asked for NOTSET there: not found)
XLEAF=; [ -z "${T1463_FILE:-}" ] || XLEAF="$T1463_FILE $MINIMAX_H3_MODEL_PATH/transformer $E/${T1463_FILE_LAYOUT}_$(basename $T1463_FILE .safetensors)_$(stat -Lc %s $T1463_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
O=$Q/out/$LABEL
export T1205_ROOT=$O T1205_LABEL=$LABEL T1205_CASES=$R/cases.json T1205_FRAME=$R/frames/ex4-first.png T1205_END=$R/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT=$OPT
for f in $XLEAF $TEST ${T1463_TURBO_ADAPTER:-} $T1205_ADAPTER $LEAF $HLEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/text_encoder \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $ENC \
  $T1205_CASES $T1205_FRAME $T1205_END $TT_METAL_CACHE $R/jit.copied; do
  [ -e "$f" ] || { echo "T1205_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1205_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SW="$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|PROMPT)|H3_VAE_DECODER)' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1205 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, optional ${OPT:-none}, flash leaf $DIG, load switches $SW"; exit 0; }
if [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  case $LABEL in e2e*)  # the tree's own test: its id must collect
    out=$(cd $R/tmp && python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$TEST" -k "$TESTK" 2>&1); echo "$out" | tail -4
    n=$(echo "$out" | grep -c "test_flash_end_to_end\[[A-Za-z]*-$TESTK\]")
    [ "$n" != 1 ] || { echo "T1205 collect ok: $(echo "$out" | grep -o "test_flash_end_to_end\[[A-Za-z]*-$TESTK\]")"; exit 0; }
    echo "T1205_INPUT -k $TESTK collects $n tests, not 1"; exit 3 ;;
  esac
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $R/tmp && T1205_ROOT=$R/tmp/collect T1205_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  rm -f $DRV
  # the mesh proof (update of 23:20 PST 12-07): the job's command starts with the device test's own mesh parameters
  [ $rc != 0 ] || { grep -q 'GALAXY_MESHES\[:1\]' $DRIVER && grep -q '\[MESH_4X8_RING\]' $TEST && (cd $R/tmp && python -c "
from models.tt_dit.tests.models.minimax_h3 import common as c
assert c.GALAXY_MESHES[0] is c.MESH_4X8_RING, 'the driver mesh is not the test mesh'
print('T1205 mesh ok: the driver takes GALAXY_MESHES[:1] and GALAXY_MESHES[0] is MESH_4X8_RING, the device test parameter:', c.MESH_4X8_RING.values[0], sorted(c.MESH_4X8_RING.values[1].items()) if isinstance(c.MESH_4X8_RING.values[1], dict) else c.MESH_4X8_RING.values[1], 'id', c.MESH_4X8_RING.id)"); } || { echo "T1205_INPUT mesh proof failed"; rc=3; }
  exit $rc
fi
grep -q '^# READY1205' $DRIVER 2>/dev/null || { echo "T1205_INPUT the driver $DRIVER is not ready"; exit 3; }
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
rm -f $O/stopped $O/done
export T1205_SHA=$want
export HOME=$O/home T1205_DEADLINE=$((START + BUDGET - 40)) T1205_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$T1205_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" load_switches "$SW"
case $LABEL in e2e*)  # the tree's own device test as it is: one verdict in e2e.json, its log in run.last.log
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$TEST" -k "$TESTK" 2>&1 | tee run.last.log | tee -a run.log
  prc=${PIPESTATUS[0]}
  line=$(grep -aE '^=+ .*(passed|failed|error|skipped).* in [0-9.]+s' run.last.log | tail -1 | tr -d '"\\')
  if [ $prc = 130 ] || [ $prc = 143 ] || { [ $prc = 124 ] && [ $left -lt 500 ]; }; then
    echo "T1205 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
  elif [ $prc = 0 ] && echo "$line" | grep -q '1 passed' && ! echo "$line" | grep -qE 'failed|error|skipped'; then v=passed
  elif [ $prc = 0 ] && echo "$line" | grep -q skipped; then v=skipped
  elif [ $prc = 1 ]; then v=failed
  elif [ $prc = 124 ]; then v="not ended in $((left - 5)) s"
  else v="error (pytest rc $prc)"; fi
  tid=$(grep -ao 'test_flash_end_to_end\[[A-Za-z0-9x-]*\]' run.last.log | head -1)
  printf '{"test": "%s", "tree": "%s", "job": "%s", "verdict": "%s", "pytest_rc": %s, "summary": "%s", "log": "%s"}\n' \
    "${tid:-no test id in the log (-k $TESTK)}" "$want" "$T1205_JOB" "$v" "$prc" "$line" "$O/run.last.log" > $O/e2e.json
  echo "T1205 $LABEL: the device test $v ($line)"
  touch $O/done; exit 0 ;;  # every verdict is a record: the next arm of the job still runs
esac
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
