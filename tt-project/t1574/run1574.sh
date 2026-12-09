#!/bin/bash
# run1574.sh: task 1574's copy of t1560/run1560.sh (itself t1526/run1526.sh on the shared build) for Flash's own rungs 73728 (10 s text)
# and 75776 (10 s first keyframe): the same job on the shared build of fasth3-build (/home/smarton/fasth3/data/builds/f1d42f712847). Below, task 1526's words (at
# 1344x768; MINIMAX_H3_AGMM_TABLE_FLOOR=0 turns Flash's own rungs and the table floor off), laid over task 1442's build
# (worktrees/t1442-build). Read-only inputs stay task 1444's (/home/smarton/fasth3/data/t1444: the weight cache
# dit_cache and the pictures); everything this task writes goes under /home/smarton/fasth3/data/t1526 (tree copies by
# mktree1526.sh, clips, tmp and its own copy of the kernel cache, jit). Driver: t1526/drive_flash1526.py; scenes:
# t1526/cases1526.json (ex4, mo, sc1).
# run1526.sh <commit> <label> <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job. The arm is the label; every arm has the keys the port is served with:
# MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0.
#   flashon*   Flash, the served keys alone: Flash's own rungs and the table floor are the tree's default (ON; the
#              10 s text request pads to 73728 at H1, the 10 s first-keyframe request to 75776 at H2; both 76800 at the base)
#   flashoff*  Flash, the served keys and MINIMAX_H3_AGMM_TABLE_FLOOR=0 (not used by chain1574.sh)
#   flashld*   Flash, the served keys, MINIMAX_H3_AGMM_TABLE_FLOOR=0 and the rungs 73728,75776 added to the ladder by the
#              driver (T1488_LADDER; arms 2b and 2e, no floor). flashld-s1574*: the rungs 74752,76288 (DENSE2, the spread arm)
#   served*    kept from the 1488 script, not used by chain1526.sh: the base (non-Flash) Turbo pipeline, h and l tokens.
# A Flash label takes Flash tokens only, a served label h and l tokens only.
# Set for every clip alike: MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs anyway). Host load (uptime) is
# printed at the start and the end of the job and kept in <out>/load.txt.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:?plan}; OPT=${5:-}; [ "$OPT" != - ] || OPT=
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1444; Q=/home/smarton/fasth3/data/t1526; D=$P/t1526
B=/home/smarton/fasth3/data/builds/f1d42f712847; BUILD=$(git -C $B rev-parse HEAD 2>/dev/null); JIT=$Q/jit
[ -e $B/.fh-build-ok ] || { echo "T1205_INPUT the shared build $B is not finished (no .fh-build-ok)"; exit 3; }
W=$Q/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1205_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1205_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1205_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1205_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
unset T1488_VSA T1488_LADDER T1205_LIGHTX2V
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_SOL_POOLED \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_TABLE_FLOOR MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_ALLOW_DOWNLOAD
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash
case $LABEL in
flashon*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0; PASSES=flash ;;
flashoff*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_TABLE_FLOOR=0; PASSES=flash ;;  # after the unset list
# flashld*: dense, no floor, the rungs 73728,75776 (flashld-s1574*: 74752,76288) as plain rungs of the ladder (the driver adds them)
flashld-s1574*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_TABLE_FLOOR=0 T1488_LADDER=74752,76288; PASSES=flash ;;
flashld*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_TABLE_FLOOR=0 T1488_LADDER=73728,75776; PASSES=flash ;;
served*) export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0; PASSES="hyperflow lightx2v" ;;
*) echo "T1205_INPUT unknown label $LABEL"; exit 2 ;;
esac
# The plan's tokens by the model that renders them: h... the HyperFlow adapter, l... LightX2V, the rest Flash.
sub() { case $1 in hyperflow) r='^w?h' ;; lightx2v) r='^w?l' ;; *) r='^w?(ex4|mo|sc1)' ;; esac; echo "$PLAN" | tr ',' '\n' | grep -E "$r" | paste -sd, -; }
n=0; for m in flash hyperflow lightx2v; do
  p=$(sub $m || true); [ -n "$p" ] || continue
  case " $PASSES " in *" $m "*) n=$((n + $(echo "$p" | tr ',' '\n' | grep -c .))) ;; *) echo "T1205_INPUT label $LABEL renders no $m clip ($p)"; exit 2 ;; esac
done
[ $n = "$(echo "$PLAN" | tr ',' '\n' | grep -c .)" ] || { echo "T1205_INPUT plan $PLAN: a token no pass of $LABEL renders"; exit 2; }
[ -z "$OPT" ] || { echo "T1205_INPUT no optional plan in task 1526"; exit 2; }
unset T1205_FIRST  # set per pass below
LB=$(echo "$LABEL" | tr - _)  # a label with a hyphen (flashon-mo): the driver copy's file name takes an underscore
DRIVER=$D/drive_flash1526.py
export T1205_LIGHTX2V=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
export T1205_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
F=$MINIMAX_H3_FLASH_PATH/fl2va_bf16
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
LEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
HLEAF=$E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
LLEAF=$E/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$Q/out/$LABEL
export T1205_ROOT=$O T1205_LABEL=$LABEL T1205_CASES=$D/cases1526.json T1205_FRAME=$R/frames/ex4-first.png T1205_END=$R/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT=$OPT
for f in $T1205_ADAPTER $T1205_LIGHTX2V $LEAF $LLEAF $HLEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/text_encoder \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $ENC \
  $T1205_CASES $T1205_FRAME $T1205_END $TT_METAL_CACHE $Q/jit.copied; do
  [ -e "$f" ] || { echo "T1205_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1205_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
SW="$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|PROMPT|DYNAMIC)|H3_VAE_DECODER|LTX_TRACED|T1488_VSA|T1488_LADDER)' | sort | tr '\n' ' ')"
[ "$BUDGET" != check ] || { echo "T1205 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, passes $PASSES, flash leaf $DIG, load switches $SW"; exit 0; }
if [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LB}_collect.py
  cp $DRIVER $DRV; rc=0
  (cd $Q/tmp && T1205_ROOT=$Q/tmp/collect T1205_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  # the plan of each pass through the driver's own parser, and each adapter's digest against its leaf's name
  for m in $PASSES; do
    p=$(sub $m || true); [ -n "$p" ] || continue
    (cd $Q/tmp && T1205_ROOT=$Q/tmp/collect T1205_DEADLINE=0 T1205_FIRST=$m T1205_PLAN=$p HLEAF=$HLEAF LLEAF=$LLEAF python - "$DRV" <<'PY'
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("drv", sys.argv[1]); d = importlib.util.module_from_spec(spec); spec.loader.exec_module(d)
todo = d._plan()
first = os.environ["T1205_FIRST"]
assert all(c["model"] == first for c in todo), todo
lora = {"hyperflow": d.ADAPTER, "lightx2v": d.LIGHT}.get(first)
dig = d.pt._file_digest(lora) if lora else None
leaf = {"hyperflow": os.environ["HLEAF"], "lightx2v": os.environ["LLEAF"]}.get(first)
assert dig is None or f"_{dig[:12]}_x1.0/" in leaf, (dig, leaf)
print(f"T1205 collect pass {first}: {[(c['name'], c['frames'], c['forwards'], c['mode'], c['seed'], c['warm']) for c in todo]}, adapter digest {dig and dig[:12]} (its leaf is there)")
PY
    ) || rc=$?
  done
  rm -f $DRV; exit $rc
fi
grep -q '^# READY1205' $DRIVER 2>/dev/null || { echo "T1205_INPUT the driver $DRIVER is not ready"; exit 3; }
mkdir -p $O/home $Q/tmp; cd $O || exit 3
export T1205_SHA=$want
export HOME=$O/home T1205_DEADLINE=$((START + BUDGET - 40)) T1205_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
load() { echo "T1205 load $1: $(uptime | sed 's/^ *//')"; echo "$T1205_JOB $1 $(date +%s) $(cut -d' ' -f1-3 /proc/loadavg)" >> $O/load.txt; }
load start
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$((START + BUDGET - $(date +%s)))" job "$T1205_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" passes "$PASSES" load_switches "$SW"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LB}_job.py
cp $DRIVER $DRV
rc=0
for m in $PASSES; do  # one process, one model load, per model the plan names
  p=$(sub $m || true); [ -n "$p" ] || continue
  left=$((START + BUDGET - $(date +%s)))
  [ $left -ge 150 ] || { echo "T1205 $LABEL: $left s left before the $m pass ($p): resumable"; rc=7; break; }
  rm -f $O/stopped $O/done
  export T1205_FIRST=$m T1205_PLAN=$p
  echo "T1205 pass $m: plan $p, $left s left"
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t1205 2>&1 | tee run.last.log | tee -a run.log
  prc=${PIPESTATUS[0]}
  if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
    [ -e $O/done ] && continue
    echo "T1205 $LABEL: the test passed but the $m plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; rc=7
  elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
    echo "T1205 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; rc=7
  elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
    echo "T1205 $LABEL: cut by the test's own timeout (rc $prc): resumable"; rc=7
  else
    echo "T1205_PYTEST_FAIL $LABEL pass $m rc=$prc"; rc=6
  fi
  break
done
rm -f $DRV
load end
[ $rc != 0 ] || echo "T1205 $LABEL: ok"
exit $rc
