#!/bin/bash
# t906 blx04 broker job: ref2va set-up with the token refiner's prompt padding as one attention window (old)
# against the head's 64 windows (new), on 10Eros-Max ref2va as sulphur serves it (test_t906_drive.py says what
# each arm and clip does). One model load, 158 then 243 frames.
# Built tree (read only): worktrees/t764 (dd353bb06b04: ttnn and tt_metal equal the head's).
# Python under test: worktrees/t906 at HEAD_SHA. Kernel cache: $R/jit, hard links of t856's.
# Disk is checked before the submit, not here. The job ends itself before 600 s: the driver starts no clip that
# would run past its end, and a later job skips the lengths whose file is in out/.
# Exit 0: both lengths are done (out/complete). 7: the test passed, a length remains. Anything else: failed, see out/run.<n>.log.
set -o pipefail
R=/home/smarton/fasth3/data/t906; B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t906; D=/home/smarton/fasth3/tt-metal/tt-project/t906
HEAD_SHA=79c14352fe7
T0=$(date +%s); END=$((T0 + ${T906_BUDGET:-570}))
case "$(git -C $W rev-parse HEAD)" in $HEAD_SHA*) ;; *) echo "[t906] $W is not at $HEAD_SHA"; exit 3;; esac
git -C $W diff --quiet HEAD -- models || { echo "[t906] $W/models differs from its HEAD"; exit 3; }
git -C $W diff --quiet dd353bb06b04 HEAD -- ttnn tt_metal || { echo "[t906] $W: ttnn or tt_metal differ from the built tree"; exit 3; }
git -C $B diff --quiet dd353bb06b04 -- ttnn tt_metal || { echo "[t906] build tree $B differs from dd353bb06b04"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE
for v in $(env | grep -oE '^H3_SOL_[A-Z0-9_]*'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
CASES=/home/smarton/fasth3/data/t865/cases
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer_ref $H3_TRANSFORMER_FILE \
    $TT_METAL_CACHE $TT_DIT_CACHE_DIR $CASES/cases.json $CASES/ex1_sheet.jpg $D/test_t906_drive.py; do
  [ -r $f ] || { echo "[t906] missing $f"; exit 3; }; done
OUT=$R/out; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
[ -e $OUT/complete ] && { echo "[t906] both lengths are done"; echo "T906_EXIT=0"; exit 0; }
export HOME=$OUT/home PYTHONPATH=$W:$B/ttnn:$B/tools
export T906_OUT=$OUT T906_CASES=$CASES T906_END=$((END - 40))
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t906_drive.py
cp $D/test_t906_drive.py $DRV; trap 'rm -f $DRV' EXIT
LOG=$OUT/run.$(ls $OUT/run.*.log 2>/dev/null | wc -l).log
left=$((END - $(date +%s)))
echo "[t906] host=$(hostname) commit=$(git -C $W rev-parse HEAD) built=dd353bb06b04 $(date '+%F %T %Z'), $left s" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T906_|PYTHONPATH|HOME)' | sort >> $LOG
child=
trap '[ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 45)) "$DRV::test_t906" > >(tee -a $LOG) 2>&1 &
child=$!
wait $child; prc=$?
[ $prc -gt 128 ] && { wait $child; prc=$?; }
sleep 1
echo "[t906] pytest rc=$prc" | tee -a $LOG
ls $OUT/*.json 2>/dev/null | tee -a $LOG
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" $LOG; then
  [ -e $OUT/complete ] && { echo "T906_EXIT=0"; exit 0; }
  echo "T906_EXIT=7 (a length remains)"; exit 7
fi
echo "T906_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
