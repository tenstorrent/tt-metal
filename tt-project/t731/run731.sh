#!/bin/bash
# t731 device job, run by blx06's broker (preemptable, -t 600): 10Eros H3 ref2v clips as sulphur's h3-10eros-r2v
# serves them (ref2va twin, its pruned 10Eros ref2va file, 158 frames 1344x768, 5-point grid), one fidelity arm per
# job: hifi2 or lofi sets MINIMAX_H3_SDPA_MM_FIDELITY to it. tt-project/t725/run725.sh's layout: the head's Python
# (COMMIT, origin/ltx-rt) comes first on PYTHONPATH from the overlay worktrees/t731 (stage731.sh); TT_METAL_HOME
# stays #702's staged built tree (ledger #5604), so its warm kernel cache still matches. The 10Eros ref2va file is
# sulphur's (read only); the DiT cache is FastH3's own (the first job builds the ref2va leaf cold).
# Output: data/t731/out_<arm>, kept between jobs: a job that ran out of time is run again and renders only the clips
# not yet on disk. Ends itself by T731_BUDGET s (default 540). SIGTERM (a preempt) interrupts pytest so the mesh closes.
set -o pipefail
J=${1:?arm}
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; O=$P/tt-project/worktrees/t731
D=$P/tt-project/t731; D2=$P/tt-project/t702; R2=/home/smarton/fasth3/data/t702; R=/home/smarton/fasth3/data/t731
T0=$(date +%s); END=$((T0 + ${T731_BUDGET:-540}))
say() { echo "[t731 $(date +%H:%M:%S)] $*"; }
case $J in hifi2|lofi) ;; *) say "unknown arm $J"; exit 2;; esac
unset MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY
export MINIMAX_H3_SDPA_MM_FIDELITY=$J
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { say "/home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { say "~/fasth3/data ${gb}G"; exit 5; }
[ -s $D/COMMIT ] && [ "$(cat $O/T731_COMMIT 2>/dev/null)" = "$(cat $D/COMMIT)" ] || { say "overlay commit stamp mismatch"; exit 4; }
[ "$(cat $W/T702_COMMIT 2>/dev/null)" = f54355e39aa6aa8753644b306cf8cf01d3c5c517 ] || { say "built tree stamp mismatch"; exit 4; }
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$O:$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
# the served worker's env (sulphur h3-10eros-r2v), as run707.sh has it for the t2va worker
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/sulphur/models/10eros-max/10Eros_Max_h3_TURBO_ref2va_beta2_nogrid.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t697/dit_cache/eros TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1
export TT_METAL_CACHE=$R2/jit TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
export T702_CASES=$R/cases T702_SEEDS=0,1,2,3,4
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $O/conftest.py $O/pytest.ini $MINIMAX_H3_MODEL_PATH/transformer_ref \
  $H3_TRANSFORMER_FILE $TT_DIT_CACHE_DIR $D/test_t731_drive.py $D2/h3_serving_guard.py $R/cases/cases.json $R2/jit; do
  [ -r $f ] || { say "missing $f"; exit 3; }
done
OUT=$R/out_$J; mkdir -p $OUT/home $R/tmp; cd $OUT; export HOME=$OUT/home T702_OUT=$OUT
rm -f $OUT/complete
DRV=$O/models/tt_dit/tests/models/minimax_h3/test_t731_drive.py; cp $D/test_t731_drive.py $DRV
child=
trap 'rm -f $DRV' EXIT
trap 'say "SIGTERM: interrupting pytest"; [ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
say "arm $J on $(hostname -s), overlay $(cat $O/T731_COMMIT), flag '${MINIMAX_H3_SDPA_MM_FIDELITY-unset}', seeds $T702_SEEDS, chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$")" | tee -a $OUT/$J.log

left=$((END - $(date +%s)))
T702_END=$((END - 60)) timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $O/pytest.ini --rootdir=$O -sv \
  -p no:cacheprovider --timeout=$((left - 45)) "$DRV::test_t731_arm" > >(tee -a $OUT/$J.log) 2>&1 &
child=$!; wait $child; rc=$?
while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
child=
grep -hE "\[t702|\[t731|denoise breakdown|VAE decode profile|FATAL|Error|error:|FAILED|PASSED|Traceback|TDP" $OUT/$J.log 2>/dev/null \
  | grep -v "deprecated" | cut -c1-400 | tail -400 > $OUT/key.txt
say "chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$") after"
say "arm $J rc=$rc after $(( $(date +%s) - T0 )) s, $(ls $OUT/gen_ref2v_*_s*.json 2>/dev/null | wc -l) clips on disk"
exit $rc
