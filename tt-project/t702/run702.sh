#!/bin/bash
# t702 device job, run by blx06's broker (preemptable, -t 600): one arm of the ring-SDPA matmul fidelity A/B on
# 10Eros H3 as sulphur serves it. Profiler off. Usage: run702.sh <cold|hifi2|lofi|hifi2x>.
#   cold    flag unset, the two warm clips only (fills the kernel cache of this tree)
#   hifi2   flag unset (today's HiFi2): warm + ex1/ex2 x seeds 0-2, t2v then fl2v
#   lofi    MINIMAX_H3_SDPA_MM_FIDELITY=lofi, same clips
#   hifi2x  MINIMAX_H3_SDPA_MM_FIDELITY=hifi2, same clips (drift check; shows the explicit value equals unset)
# Ends itself by T702_BUDGET s (default 540). SIGTERM (a preempt) interrupts pytest so the mesh closes; every job
# can be run again (caches stay on disk).
set -o pipefail
J=${1:?job}
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; D=$P/tt-project/t702; R=/home/smarton/fasth3/data/t702
T0=$(date +%s); END=$((T0 + ${T702_BUDGET:-540}))
say() { echo "[t702 $(date +%H:%M:%S)] $*"; }
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { say "/home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { say "~/fasth3/data ${gb}G"; exit 5; }
[ -s $D/COMMIT ] && [ "$(cat $W/T702_COMMIT 2>/dev/null)" = "$(cat $D/COMMIT)" ] || { say "tree commit stamp mismatch"; exit 4; }
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
# the served worker's env (sulphur ltx_server/config.py worker-env builder); TT_DIT_CACHE_VERIFY left out (load time only)
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
# the weights cache is t697's (our own, same checkpoint and layout); the kernel cache is this tree's
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t697/dit_cache/eros TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1
export TT_METAL_CACHE=$R/jit TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
export T702_CASES=$R/cases
unset MINIMAX_H3_SDPA_MM_FIDELITY
case $J in
cold) export T702_SEEDS= ;;
hifi2) ;;
lofi) export MINIMAX_H3_SDPA_MM_FIDELITY=lofi ;;
hifi2x) export MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 ;;
*) say "unknown job $J"; exit 2 ;;
esac
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE \
  $TT_DIT_CACHE_DIR $D/test_t702_drive.py $R/cases/cases.json; do [ -r $f ] || { say "missing $f"; exit 3; }; done
OUT=$R/out_$J; rm -rf $OUT; mkdir -p $OUT/home $R/tmp $R/jit; cd $OUT; export HOME=$OUT/home T702_OUT=$OUT
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t702_drive.py; cp $D/test_t702_drive.py $DRV
child=
trap 'rm -f $DRV' EXIT
trap 'say "SIGTERM: interrupting pytest"; [ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
pw() { cat /sys/class/tenstorrent/tenstorrent!*/device/hwmon/hwmon*/power1_max 2>/dev/null | sort | uniq -c | tr '\n' ' '; }
say "job $J on $(hostname -s), tree $(cat $W/T702_COMMIT), flag '${MINIMAX_H3_SDPA_MM_FIDELITY-unset}', chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$"), power1_max [uW] before: $(pw)"

left=$((END - $(date +%s)))
T702_END=$((END - 60)) timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv \
  -p no:cacheprovider --timeout=$((left - 45)) "$DRV::test_t702_arm" > >(tee -a $OUT/$J.log) 2>&1 &
child=$!; wait $child; rc=$?
while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
child=
grep -hE "\[t702|denoise breakdown|VAE decode profile|FATAL|Error|error:|FAILED|PASSED|Traceback|TDP" $OUT/$J.log 2>/dev/null \
  | grep -v "deprecated" | cut -c1-400 | head -400 > $OUT/key.txt
say "chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$"), power1_max [uW] after: $(pw)"
say "job $J rc=$rc after $(( $(date +%s) - T0 )) s"
exit $rc
