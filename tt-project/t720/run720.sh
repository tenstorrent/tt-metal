#!/bin/bash
# t720 device job, run by blx06's broker (preemptable, -t 600): 10Eros H3 clips as sulphur serves it, on the branch
# of #720 (LoFi ring matmuls by default for pruned checkpoints) and #721 (FF up and to_qkv fidelity flags).
# Usage: run720.sh <arm>
#   default  every fidelity flag unset (#720's e2e), seeds 3 and 4
#   ring     MINIMAX_H3_SDPA_MM_FIDELITY=lofi, seeds 0-2 (#721's baseline arm)
#   ffup     ring + MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
#   qkv      ring + MINIMAX_H3_QKV_MM_FIDELITY=lofi
#   <arm>34  the same arm on seeds 3 and 4
# Code: TT_METAL_HOME stays #702's staged built tree (ledger #5604), so its warm kernel cache still matches (a
# copied tree compiles everything again: #709); the branch's Python comes first on PYTHONPATH from the overlay
# worktrees/t720 (stage720.sh: models/, conftest.py, pytest.ini at the commit in COMMIT). Driver, cases, caches
# and served env as tt-project/t707/run707.sh. Output: data/t720/out_<arm>.
# Ends itself by T720_BUDGET s (default 540). SIGTERM (a preempt) interrupts pytest so the mesh closes; a job can
# be run again (caches stay on disk).
set -o pipefail
J=${1:?arm}
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; O=$P/tt-project/worktrees/t720
D=$P/tt-project/t720; D2=$P/tt-project/t702; R2=/home/smarton/fasth3/data/t702; R=/home/smarton/fasth3/data/t720
T0=$(date +%s); END=$((T0 + ${T720_BUDGET:-540}))
say() { echo "[t720 $(date +%H:%M:%S)] $*"; }
unset MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY
SEEDS=0,1,2; case $J in default|*34) SEEDS=3,4 ;; esac
case ${J%34} in
  default) ;;
  ring) export MINIMAX_H3_SDPA_MM_FIDELITY=lofi ;;
  ffup) export MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_FF_UP_MM_FIDELITY=lofi ;;
  qkv) export MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_QKV_MM_FIDELITY=lofi ;;
  *) say "unknown arm $J"; exit 2 ;;
esac
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { say "/home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { say "~/fasth3/data ${gb}G"; exit 5; }
[ -s $D/COMMIT ] && [ "$(cat $O/T720_COMMIT 2>/dev/null)" = "$(cat $D/COMMIT)" ] || { say "overlay commit stamp mismatch"; exit 4; }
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
export T720_CASES=$R2/cases T720_SEEDS=$SEEDS T720_GUARD=$D2/h3_serving_guard.py
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $O/conftest.py $O/pytest.ini $MINIMAX_H3_MODEL_PATH/transformer \
  $H3_TRANSFORMER_FILE $TT_DIT_CACHE_DIR $D/test_t720_drive.py $T720_GUARD $R2/cases/cases.json $R2/jit; do
  [ -r $f ] || { say "missing $f"; exit 3; }
done
OUT=$R/out_$J; rm -rf $OUT; mkdir -p $OUT/home $R/tmp; cd $OUT; export HOME=$OUT/home T720_OUT=$OUT
DRV=$O/models/tt_dit/tests/models/minimax_h3/test_t720_drive.py; cp $D/test_t720_drive.py $DRV
child=
trap 'rm -f $DRV' EXIT
trap 'say "SIGTERM: interrupting pytest"; [ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
say "arm $J on $(hostname -s), overlay $(cat $O/T720_COMMIT), flags sdpa='${MINIMAX_H3_SDPA_MM_FIDELITY-unset}' ff_up='${MINIMAX_H3_FF_UP_MM_FIDELITY-unset}' qkv='${MINIMAX_H3_QKV_MM_FIDELITY-unset}', seeds $SEEDS, chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$")"

left=$((END - $(date +%s)))
T720_END=$((END - 60)) timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $O/pytest.ini --rootdir=$O -sv \
  -p no:cacheprovider --timeout=$((left - 45)) "$DRV::test_t720_arm" > >(tee -a $OUT/$J.log) 2>&1 &
child=$!; wait $child; rc=$?
while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
child=
grep -hE "\[t720|denoise breakdown|VAE decode profile|FATAL|Error|error:|FAILED|PASSED|Traceback|TDP" $OUT/$J.log 2>/dev/null \
  | grep -v "deprecated" | cut -c1-400 | head -400 > $OUT/key.txt
say "chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$") after"
say "arm $J rc=$rc after $(( $(date +%s) - T0 )) s"
exit $rc
