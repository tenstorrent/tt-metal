#!/bin/bash
# t707 device job, run by blx06's broker (preemptable, -t 600): seeds 3 and 4 of one arm of #702's ring-SDPA matmul
# fidelity A/B on 10Eros H3 as sulphur serves it. Same staged tree (ledger change #5604), driver, cases, caches and
# env as tt-project/t702/run702.sh; only the seeds and the output folder differ (data/t707/out_<arm>, so #702's
# seeds 0-2 in data/t702 stay). Usage: run707.sh <hifi2|lofi>   (hifi2 = flag unset, lofi = flag "lofi")
# Ends itself by T707_BUDGET s (default 540). SIGTERM (a preempt) interrupts pytest so the mesh closes; a job can
# be run again (caches stay on disk).
set -o pipefail
J=${1:?job}
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; D2=$P/tt-project/t702
R2=/home/smarton/fasth3/data/t702; R=/home/smarton/fasth3/data/t707
T0=$(date +%s); END=$((T0 + ${T707_BUDGET:-540}))
say() { echo "[t707 $(date +%H:%M:%S)] $*"; }
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { say "/home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { say "~/fasth3/data ${gb}G"; exit 5; }
[ -s $D2/COMMIT ] && [ "$(cat $W/T702_COMMIT 2>/dev/null)" = "$(cat $D2/COMMIT)" ] || { say "tree commit stamp mismatch"; exit 4; }
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
# the served worker's env, as in run702.sh
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t697/dit_cache/eros TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1
export TT_METAL_CACHE=$R2/jit TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
export T702_CASES=$R2/cases T702_SEEDS=${T707_SEEDS:-3,4}
unset MINIMAX_H3_SDPA_MM_FIDELITY
case $J in
hifi2) ;;
lofi) export MINIMAX_H3_SDPA_MM_FIDELITY=lofi ;;
*) say "unknown job $J"; exit 2 ;;
esac
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE \
  $TT_DIT_CACHE_DIR $D2/test_t702_drive.py $D2/h3_serving_guard.py $R2/cases/cases.json $R2/jit; do [ -r $f ] || { say "missing $f"; exit 3; }; done
OUT=$R/out_$J; rm -rf $OUT; mkdir -p $OUT/home $R/tmp; cd $OUT; export HOME=$OUT/home T702_OUT=$OUT
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t702_drive.py; cp $D2/test_t702_drive.py $DRV
child=
trap 'rm -f $DRV' EXIT
trap 'say "SIGTERM: interrupting pytest"; [ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
say "job $J on $(hostname -s), tree $(cat $W/T702_COMMIT), flag '${MINIMAX_H3_SDPA_MM_FIDELITY-unset}', seeds $T702_SEEDS, chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$")"

left=$((END - $(date +%s)))
T702_END=$((END - 60)) timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv \
  -p no:cacheprovider --timeout=$((left - 45)) "$DRV::test_t702_arm" > >(tee -a $OUT/$J.log) 2>&1 &
child=$!; wait $child; rc=$?
while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
child=
grep -hE "\[t702|denoise breakdown|VAE decode profile|FATAL|Error|error:|FAILED|PASSED|Traceback|TDP" $OUT/$J.log 2>/dev/null \
  | grep -v "deprecated" | cut -c1-400 | head -400 > $OUT/key.txt
say "chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$") after"
say "job $J rc=$rc after $(( $(date +%s) - T0 )) s"
exit $rc
