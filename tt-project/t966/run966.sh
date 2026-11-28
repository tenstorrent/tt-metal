#!/bin/bash
# t966 blx04 broker job (from t906/run906.sh and t959/run959.sh): the landing head's ref2va requests on 10Eros-Max
# as sulphur serves it, 4 forwards, 158 then 243 frames, one model load (drive_t966.py says what each arm and clip
# does: the head's 64 prompt windows, then the padding as one window as the control).
#   run966.sh <sha12 of the tree snapshot>
# Python under test: the snapshot $R/tree-<sha12> (prep966.sh). Binaries (read only): worktrees/t889, whose host
# build equals the snapshot's commit outside the sdpa device kernels, which are compiled from that worktree when the
# job runs. Kernel cache: $R/jit, ours. Disk is checked before the submit, not here. The job ends itself before
# 600 s: the driver starts no clip that would run past its end, and a later job skips a length that is done.
# Exit 0: both lengths are done (out/complete). 7: the test passed, a length remains. Anything else: failed, see
# out/run.<n>.log.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t966; D=$P/t966
SNAP=${1:?sha12 of the tree snapshot}; W=$R/tree-$SNAP; B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
T0=$(date +%s); END=$((T0 + ${T966_BUDGET:-570}))
die() { echo "[t966] $*"; echo "T966_EXIT=3"; exit 3; }
want=$(cat $W/COMMIT) || die "no tree snapshot at $W"
case $want in $SNAP*) ;; *) die "$W holds $want, not $SNAP" ;; esac
git -C $B diff --quiet $want -- ttnn tt_metal || die "ttnn or tt_metal in $B differ from $want"
# the op's device kernels are compiled from $B when the job runs: the host build needs only the rest to be equal
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || die "the build ($BUILD) differs from $want in host code"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI H3_SOL_ATTN H3_SOL_POOLED H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT \
  MINIMAX_H3_AUDIO_SHIFT TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED SLURM_JOB_ID H3_VAE_ASSEMBLE_BESIDE_DECODE
for v in $(env | grep -oE '^(H3_SOL_|MINIMAX_H3_LOWRES_)[A-Z0-9_]*'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
CASES=/home/smarton/fasth3/data/t865/cases
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer_ref $H3_TRANSFORMER_FILE \
    $TT_METAL_CACHE $TT_DIT_CACHE_DIR $CASES/cases.json $CASES/ex1_sheet.jpg $D/drive_t966.py; do
  [ -r $f ] || die "missing $f"; done
OUT=$R/out; mkdir -p $OUT/home $R/tmp; cd $OUT || die "no $OUT"
[ -e $OUT/complete ] && { echo "[t966] both lengths are done"; echo "T966_EXIT=0"; exit 0; }
export HOME=$OUT/home T966_OUT=$OUT T966_CASES=$CASES T966_END=$((END - 40))
python -c "import ttnn, models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 as m
assert ttnn.__file__.startswith('$B/') and m.__file__.startswith('$W/'), (ttnn.__file__, m.__file__)
assert m.PROMPT_PAD_WINDOWS == 64 and len(m.prompt_window_bounds(61439, 61440)) == 66" \
  || die "ttnn is not the built tree's or the model code is not the snapshot's"
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t966.py
cp $D/drive_t966.py $DRV; trap 'rm -f $DRV' EXIT
LOG=$OUT/run.$(ls $OUT/run.*.log 2>/dev/null | wc -l).log
left=$((END - $(date +%s)))
echo "[t966] job=${TT_DEVICE_MCP_JOB_TAG%%-*} host=$(hostname) code=$want build=$B@$BUILD $(date '+%F %T %Z'), $left s" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T966_|PYTHONPATH|HOME)' | sort >> $LOG
child=
trap '[ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 45)) "$DRV" -k test_t966 > >(tee -a $LOG) 2>&1 &
child=$!
wait $child; prc=$?
[ $prc -gt 128 ] && { wait $child; prc=$?; }
sleep 1
echo "[t966] pytest rc=$prc $(date '+%F %T %Z')" | tee -a $LOG
ls $OUT/*.json 2>/dev/null | tee -a $LOG
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" $LOG; then
  [ -e $OUT/complete ] && { echo "T966_EXIT=0"; exit 0; }
  echo "T966_EXIT=7 (a length remains)"; exit 7
fi
echo "T966_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' $LOG | cut -c1-200)" | tee -a $LOG
echo "T966_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
