#!/bin/bash
# t744 device job, run by blx06's broker (preemptable, -t 600): 10Eros H3 clips as sulphur serves it, one arm per job,
# on the build of the landing head in COMMIT (worktrees/t744, staged by stage744.sh). tt-project/t731e/run731e.sh
# with the tree, the kernel cache and the arms changed:
#   cold  the landing head, no fidelity flag, the two warm clips only (fills this build's kernel cache data/t744/jit)
#   land  the landing head (8-thread cap + LoFi default), no fidelity flag, seeds 3 and 4
#   base  the ltx-rt tip the head sits on (overlay worktrees/t744b: no cap, no LoFi default) with
#         MINIMAX_H3_SDPA_MM_FIDELITY=lofi, seeds 3 and 4
# Driver, cases, guard and served env are #707's. Output: data/t744/out_<arm>. Other tasks' folders are only read.
# Ends itself by T744_BUDGET s (default 540). SIGTERM (a preempt) interrupts pytest so the mesh closes; a job can
# be run again (caches stay on disk).
set -o pipefail
J=${1:?arm}
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t744; OB=$P/tt-project/worktrees/t744b
D=$P/tt-project/t744; D2=$P/tt-project/t702; R2=/home/smarton/fasth3/data/t702; R=/home/smarton/fasth3/data/t744
BASE=71ca37d3a62a7328fb635868a34b3b690f4cfe8f
T0=$(date +%s); END=$((T0 + ${T744_BUDGET:-540}))
say() { echo "[t744 $(date +%H:%M:%S)] $*"; }
unset MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY
case $J in
cold) O=$W; SEEDS= ;;
land) O=$W; SEEDS=3,4 ;;
base) O=$OB; SEEDS=3,4; export MINIMAX_H3_SDPA_MM_FIDELITY=lofi ;;
*) say "unknown arm $J"; exit 2 ;;
esac
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { say "/home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { say "~/fasth3/data ${gb}G"; exit 5; }
[ -s $D/COMMIT ] && [ "$(cat $W/T744_COMMIT 2>/dev/null)" = "$(cat $D/COMMIT)" ] || { say "built tree stamp mismatch"; exit 4; }
[ $J != base ] || [ "$(cat $OB/T744_BASE 2>/dev/null)" = $BASE ] || { say "base overlay stamp mismatch"; exit 4; }
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$O:$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
# the served worker's env, as in run707.sh
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t697/dit_cache/eros TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1
export TT_METAL_CACHE=$R/jit TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
export T702_CASES=$R2/cases T702_SEEDS=$SEEDS T702_GUARD=$D2/h3_serving_guard.py
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $O/conftest.py $O/pytest.ini $MINIMAX_H3_MODEL_PATH/transformer \
  $H3_TRANSFORMER_FILE $TT_DIT_CACHE_DIR $D/test_t744_drive.py $D2/h3_serving_guard.py $R2/cases/cases.json $R/jit; do
  [ -r $f ] || { say "missing $f"; exit 3; }
done
OUT=$R/out_$J; rm -rf $OUT; mkdir -p $OUT/home $R/tmp; cd $OUT; export HOME=$OUT/home T702_OUT=$OUT
DRV=$O/models/tt_dit/tests/models/minimax_h3/test_t744_drive.py; cp $D/test_t744_drive.py $DRV
child=
trap 'rm -f $DRV' EXIT
trap 'say "SIGTERM: interrupting pytest"; [ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
say "arm $J on $(hostname -s), tree $O, head $(cat $W/T744_COMMIT), flag '${MINIMAX_H3_SDPA_MM_FIDELITY-unset}', seeds '$T702_SEEDS', chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$")"

left=$((END - $(date +%s)))
T702_END=$((END - 60)) timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $O/pytest.ini --rootdir=$O -sv \
  -p no:cacheprovider --timeout=$((left - 45)) "$DRV::test_t702_arm" > >(tee -a $OUT/$J.log) 2>&1 &
child=$!; wait $child; rc=$?
while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
child=
grep -hE "\[t702|denoise breakdown|VAE decode profile|split load|FATAL|Error|error:|FAILED|PASSED|Traceback|TDP" $OUT/$J.log 2>/dev/null \
  | grep -v "deprecated" | cut -c1-400 | head -400 > $OUT/key.txt
say "chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$") after"
say "arm $J rc=$rc after $(( $(date +%s) - T0 )) s"
exit $rc
