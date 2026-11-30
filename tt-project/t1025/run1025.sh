#!/bin/bash
# t1025 blx04 broker job (t979's run979.sh, its 'land' label only): one model load on a ref2va pipeline as sulphur's
# F3 worker has it (a t2va one for a plan of t2va- cells), one plan of t979's drive_t979.py, clips exported, then the
# trace-counter proof (ref2va only).
#   run1025.sh <label> <commit> [budget seconds, default 570]
#   plan: land-<label>.plan beside this script; model: land-<label>.stem (v1tm when absent; v1t = 10Eros-Max Turbo);
#   cases: the file land-<label>.cases names (#979's fixtures/cases.json when absent)
#   Another transformer file (a re-fused Mystic): T1025_FILE=<file named <stem>.safetensors> T1025_OUT=<folder>; the clips
#   then go to <folder>/out-land-<sha12>, the converted weights to <folder>/dit_cache (rerun1025.sh sets this up).
# Python comes from the tree snapshot t979/prep979.sh made of <commit>; the binaries from #889's built landing
# worktree, whose ttnn and tt_metal equal that commit: no new build. Data root, kernel cache, converted weights and
# fixtures are #979's (/home/smarton/fasth3/data/t979). Output: out-land-<sha12>/ there; job log in batch-<label>/.
# Ends itself before the broker's 600 s limit. Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: every clip of the plan is there; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
LABEL=${1:?label}; SHA=${2:?commit}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t979; D=$P/t979; D7=$P/t1025
W=$R/tree-${SHA:0:12}; B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1025] $*"; echo "T979_EXIT=3"; exit 3; }
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
T0=$(date +%s); END=$((T0 + BUDGET))
PLAN=$(cat $D7/land-$LABEL.plan) || die "no land-$LABEL.plan"
STEM=$(cat $D7/land-$LABEL.stem 2>/dev/null || echo v1tm); O=${T1025_OUT:-$R}/out-land-${SHA:0:12}; EXPORT=1; PROOF=1
CASES=$(cat $D7/land-$LABEL.cases 2>/dev/null || echo $R/fixtures/cases.json)
case $PLAN in *t2va-*) PROOF=0 ;; esac
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || die "no tree snapshot of $SHA at $W"
git -C $B diff --quiet $want -- ttnn tt_metal || die "ttnn or tt_metal in $B differ from $want"
# the op's device kernels are compiled from $B when the job runs: the host build needs only the rest to be equal
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || die "the build ($BUILD) differs from $want in host code"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI H3_SOL_ATTN H3_SOL_POOLED H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
K=${T1025_OUT:-$R}/dit_cache
export TT_DIT_CACHE_DIR=$K MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$K/minimax-h3
# the file is looked up at each job start: sulphur keeps a new one in models/v1/staging-m025/ until it deploys it
TF=${T1025_FILE:-$(bash $P/t997/where025.sh $STEM)} || die "no whole $STEM.safetensors on this box (where025.sh)"
export H3_TRANSFORMER_FILE=$TF H3_TRANSFORMER_LAYOUT=comfy_pruned
[ "$(basename $H3_TRANSFORMER_FILE .safetensors)" = "$STEM" ] || die "$H3_TRANSFORMER_FILE is not named $STEM.safetensors"
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $LEAF/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7"
NEED="$NEED $CASES $D/drive_t979.py $D/fasth3_ab.py $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
rm -f $O/stopped $O/done_$LABEL
OUT=$O/batch-$LABEL; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T979_ROOT=$O T979_PLAN=$PLAN T979_CASES=$CASES T979_DIR=$D T979_LABEL=$LABEL
export T979_EXPORT=$EXPORT T979_TRACE_PROOF=$PROOF T979_DEADLINE=$((END - 40)) T979_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t979.py
cp $D/drive_t979.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t979] label=$LABEL plan=$PLAN budget=$BUDGET job=$T979_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T979|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t979 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t979] $LABEL rc=$prc passed=$ok done=$([ -e $O/done_$LABEL ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no)" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done_$LABEL ]; then echo "T979_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || grep -q "KeyboardInterrupt" run.last.log; then echo "T979_EXIT=7 (a rerun resumes)"; exit 7; fi
echo "T979_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T979_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
