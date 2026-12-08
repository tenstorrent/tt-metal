#!/bin/bash
# run1520.sh <label> <budget s, at most 570>|check <plan or @file> [<optional plan>|-]
# One blx04 broker job of task #1520 (ErosMax colour trims at the other served lengths and sizes): one model load of
# the low-step ErosMax file, then the plan's two-pass start-picture clips with drive_t1520.py (beside this script),
# each seed as served (arm 2p) and with MINIMAX_H3_CHROMA_RAMP_TRIM=0 for that request (arm 2o), kept as lossless
# yuv420p frames under /home/smarton/fasth3/data/t1520/out/<label>.
# run1318.sh's form with run1519p.sh's load: the tree is the commit in HEAD.sha beside this script, a git archive
# copy prep1520.sh made (tree-<sha12>); the build is the worktree t1140-land, as task 1519 ran (its C++ sources must
# match the tree's, checked below); the kernel and weight caches are the copies prep1520.sh made.
# A plan given as @file is read from that file (tokens joined by commas). A warm-up kept by an earlier job does not
# warm this one: the driver renders it again where a timed clip of its shape is still missing (run1318.sh did that
# here in bash).
#   label   v1t      the low-step ErosMax file /home/sulphur/models/v1/v1t.safetensors
# Load switches, as serving sets them for the ErosMax modes (run1519p.sh, label v1tp): H3_SOL_ATTN=0,
# H3_VAE_TILE_OVERLAP=32, MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced,
# MINIMAX_H3_FF_UP_MM_FIDELITY=lofi, MINIMAX_H3_SDPA_MM_FIDELITY=lofi, MINIMAX_H3_DYNAMIC_LENGTH=0 and
# MINIMAX_H3_LOWRES_UPSCALER (task 1104's checked copy, read only). Both colour keys (MINIMAX_H3_CHROMA_RAMP_TRIM,
# MINIMAX_H3_CHROMA_PICTURE_REF) are unset at load. Per request the driver sets MINIMAX_H3_SAMPLER,
# MINIMAX_H3_PROMPT_KEYFRAMES=0, the two-pass keys and, for arm 2o only, MINIMAX_H3_CHROMA_RAMP_TRIM=0.
# Set for every clip alike: LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (no warm-up runs at load anyway).
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.
set -o pipefail
LABEL=${1:?label}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:-}; [ "$OPT" != - ] || OPT=
case $PLAN in @*) PLAN=$(tr -d ' \n' < "${PLAN#@}") || exit 2; [ -n "$PLAN" ] || { echo "T1520_INPUT empty plan file"; exit 2; } ;; esac
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1520; D=$(cd "$(dirname "$0")" && pwd)
SHA=$(head -c 40 "$D/HEAD.sha" 2>/dev/null); [ ${#SHA} = 40 ] || { echo "T1520_INPUT no commit in $D/HEAD.sha"; exit 3; }
B=$P/worktrees/t1140-land; BUILD=$(cat $P/t1140/COMMIT.build); JIT=$R/jit
[ "$(cat $P/t1140/build1140.done 2>/dev/null)" = 0 ] || { echo "T1520_INPUT task 1140's build is not finished clean"; exit 3; }
W=$R/tree-${SHA:0:12}; PIPE=$W/models/tt_dit/pipelines/minimax_h3
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1520_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1520_INPUT no tree copy of $SHA at $W (run prep1520.sh)"; exit 3; }
grep -q '^CHROMA_RAMP_TRIM_ENV = "MINIMAX_H3_CHROMA_RAMP_TRIM"' $PIPE/policy.py &&
  grep -q '^CHROMA_PICTURE_REF_ENV = "MINIMAX_H3_CHROMA_PICTURE_REF"' $PIPE/policy.py &&
  grep -q '^    def _decode_on_frames(' $PIPE/pipeline_minimax_h3.py ||
  { echo "T1520_INPUT the tree copy at $W has no colour trim (its two keys, the decode hook)"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1520_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1520_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT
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
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD MINIMAX_H3_LOWRES_KEYFRAME_CLEAN \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_PROMPT_KEYFRAMES MINIMAX_H3_REFINE_COLOR MINIMAX_H3_CHROMA_RAMP_TRIM MINIMAX_H3_CHROMA_PICTURE_REF CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache
case $LABEL in
v1t) STEM=v1t ;;
*) echo "T1520_INPUT unknown label $LABEL"; exit 2 ;;
esac
DRIVER=$D/drive_t1520.py
export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors
export H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
export T1520_LOAD_KEYS="H3_SOL_ATTN H3_VAE_TILE_OVERLAP MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_LOWRES_UPSCALER"
E=$TT_DIT_CACHE_DIR/minimax-h3
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162  # float32, the tree's default
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
O=$R/out/$LABEL
export T1520_ROOT=$O T1520_LABEL=$LABEL T1520_CASES=$R/cases.json T1520_FRAMES=$R/frames \
  T1520_PLAN=$PLAN T1520_OPT=$OPT
MODEL_DIR=$MINIMAX_H3_MODEL_PATH/transformer
for f in $H3_TRANSFORMER_FILE $LEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MODEL_DIR \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
  $ENC $MINIMAX_H3_LOWRES_UPSCALER \
  $T1520_CASES $T1520_FRAMES $DRIVER $TT_METAL_CACHE; do
  [ -e "$f" ] || { echo "T1520_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1520_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
# Every plan token has the driver's form and names one of its arms, and its start picture is staged (a bad token
# would otherwise fail the test after the device is open). Prints a note for a shape the tree does not trim.
PICS=$(python3 -I - "$DRIVER" "$PLAN,$OPT" $PIPE/policy.py <<'PY'
import ast, re, sys
arms = next(ast.literal_eval(n.value) for n in ast.parse(open(sys.argv[1]).read()).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ARMS")
form = re.compile(r"ex4s-(\d+)-(\d+)x(\d+)-f(4|6|8)-(%s)-s(\d+)(-w)?" % "|".join(map(re.escape, arms)))
tokens = [t for t in sys.argv[2].split(",") if t]
bad = [t for t in tokens if not form.fullmatch(t)]
if bad or len(set(tokens)) != len(tokens):
    sys.exit(f"bad or repeated plan token: {bad or sorted(t for t in set(tokens) if tokens.count(t) > 1)}")
print(" ".join(sorted({"ex4-first-%sx%s.png" % form.fullmatch(t).group(2, 3) for t in tokens})))
# A note, no refusal: on a two-pass shape the tree does not list, arms 2p and 2o are the same clip.
table = re.search(r"^CHROMA_RAMP_TRIM: .*?^}", open(sys.argv[3]).read(), re.M | re.S).group(0)
listed = {m.group(1, 2, 3) for m in re.finditer(r"^ +\((\d+), (\d+), (\d+), 8, \d+, \d+, 3\),", table, re.M)}
off = sorted({"-".join(g[:3]) for g in (form.fullmatch(t).groups() for t in tokens)
              if g[4] in ("2p", "2o") and g[3] == "8" and g[:3] not in listed})
if off:
    print(f"T1520 note: the tree lists no colour trim for (seconds-width-height) {off}: 2p and 2o are the same there",
          file=sys.stderr)
PY
) || { echo "T1520_INPUT a plan token is not one of the driver's"; exit 2; }
for f in $PICS; do [ -e "$T1520_FRAMES/$f" ] || { echo "T1520_INPUT missing start picture $T1520_FRAMES/$f"; exit 3; }; done
grep -q '^# READY1520' $DRIVER 2>/dev/null || { echo "T1520_INPUT the driver $DRIVER is not ready"; exit 3; }
[ "$BUDGET" != check ] || { echo "T1520 check ok: $LABEL on $SHA, build $BUILD in $B, plan $PLAN, optional ${OPT:-none}, pictures $PICS, file $H3_TRANSFORMER_FILE, load switches $(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|CHROMA|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"; exit 0; }
if [ "${T1520_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1520_${LABEL}_collect.py
  mkdir -p $R/tmp/collect-home; cp $DRIVER $DRV; rc=0
  (cd $R/tmp && HOME=$R/tmp/collect-home T1520_ROOT=$R/tmp/collect T1520_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1520) || rc=$?
  exit $rc  # the driver copy stays in the data tree; the next run writes over it
fi
left=$((START + BUDGET - $(date +%s)))
mkdir -p $O/home $R/tmp; cd $O || exit 3
for f in stopped done; do [ ! -e $O/$f ] || mv -f $O/$f $O/$f.old; done
export T1520_COMMIT=$want
export HOME=$O/home T1520_DEADLINE=$((START + BUDGET - 40)) T1520_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" build "$BUILD in $B" left "$left" job "$T1520_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PLAN" opt "$OPT" file "$H3_TRANSFORMER_FILE" \
  load_switches "$(env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|CHROMA|DYNAMIC)|H3_VAE_DECODER|H3_VAE_TILE)' | sort | tr '\n' ' ')"
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1520_${LABEL}_job.py
cp $DRIVER $DRV
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1520 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
: # the driver copy stays in the data tree; the next job writes over it
nerr=$(find $O -maxdepth 1 -name "$LABEL-*.error" | wc -l)
if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
  if [ -e $O/done ]; then echo "T1520 $LABEL: ok, $nerr clips with an .error file"; exit 0; fi
  echo "T1520 $LABEL: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1520 $LABEL: stopped by the clock or a signal (rc $prc): resumable"; exit 7
elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
  echo "T1520 $LABEL: cut by the test's own timeout (rc $prc): resumable"; exit 7
fi
echo "T1520_PYTEST_FAIL $LABEL rc=$prc"; exit 6
