#!/bin/bash
# t731e device job, run by blx06's broker (preemptable, -t 600): 10Eros H3 clips as sulphur serves it on the landing
# head in COMMIT, no fidelity flag, seeds 3 and 4. tt-project/t707/run707.sh with one change: the head's Python
# comes first on PYTHONPATH from the overlay worktrees/t731e (stage731e.sh), as in t720/run720.sh, and the driver is
# test_t731e_drive.py (the t702 driver with its fidelity line fitted to this head). TT_METAL_HOME
# stays #702's staged built tree (ledger #5604), so its warm kernel cache still matches. Driver, cases, caches and
# served env are #707's. Output: data/t731e/out_<arm> (arm: land). #707's folders are only read.
# Ends itself by T731e_BUDGET s (default 540). SIGTERM (a preempt) interrupts pytest so the mesh closes; a job can
# be run again (caches stay on disk).
set -o pipefail
J=${1:?arm}
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; O=$P/tt-project/worktrees/t731e
D=$P/tt-project/t731e; D2=$P/tt-project/t702; R2=/home/smarton/fasth3/data/t702; R=/home/smarton/fasth3/data/t731e
T0=$(date +%s); END=$((T0 + ${T731e_BUDGET:-540}))
say() { echo "[t731e $(date +%H:%M:%S)] $*"; }
[ "$J" = land ] || { say "unknown arm $J"; exit 2; }
unset MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { say "/home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { say "~/fasth3/data ${gb}G"; exit 5; }
[ -s $D/COMMIT ] && [ "$(cat $O/T731e_COMMIT 2>/dev/null)" = "$(cat $D/COMMIT)" ] || { say "overlay commit stamp mismatch"; exit 4; }
[ "$(cat $W/T702_COMMIT 2>/dev/null)" = f54355e39aa6aa8753644b306cf8cf01d3c5c517 ] || { say "built tree stamp mismatch"; exit 4; }
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$O:$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
# the served worker's env, as in run707.sh
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t697/dit_cache/eros TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1
export TT_METAL_CACHE=$R2/jit TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
export T702_CASES=$R2/cases T702_SEEDS=3,4
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $O/conftest.py $O/pytest.ini $MINIMAX_H3_MODEL_PATH/transformer \
  $H3_TRANSFORMER_FILE $TT_DIT_CACHE_DIR $D/test_t731e_drive.py $D2/h3_serving_guard.py $R2/cases/cases.json $R2/jit; do
  [ -r $f ] || { say "missing $f"; exit 3; }
done
OUT=$R/out_$J; rm -rf $OUT; mkdir -p $OUT/home $R/tmp; cd $OUT; export HOME=$OUT/home T702_OUT=$OUT
DRV=$O/models/tt_dit/tests/models/minimax_h3/test_t731e_drive.py; cp $D/test_t731e_drive.py $DRV
child=
trap 'rm -f $DRV' EXIT
trap 'say "SIGTERM: interrupting pytest"; [ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
say "arm $J on $(hostname -s), overlay $(cat $O/T731e_COMMIT), flag '${MINIMAX_H3_SDPA_MM_FIDELITY-unset}', seeds $T702_SEEDS, chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$")"

left=$((END - $(date +%s)))
T702_END=$((END - 60)) timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $O/pytest.ini --rootdir=$O -sv \
  -p no:cacheprovider --timeout=$((left - 45)) "$DRV::test_t702_arm" > >(tee -a $OUT/$J.log) 2>&1 &
child=$!; wait $child; rc=$?
while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
child=
grep -hE "\[t702|denoise breakdown|VAE decode profile|FATAL|Error|error:|FAILED|PASSED|Traceback|TDP" $OUT/$J.log 2>/dev/null \
  | grep -v "deprecated" | cut -c1-400 | head -400 > $OUT/key.txt
say "chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$") after"
say "arm $J rc=$rc after $(( $(date +%s) - T0 )) s"
exit $rc
