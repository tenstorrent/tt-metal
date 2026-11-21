#!/bin/bash
# t748 device job, run by blx06's broker (preemptable, -t 600): one ring joint SDPA call at 10Eros H3's shape under
# the DRAM device profiler, in the profiling-only tree worktrees/t748 (stage748.sh: #702's built tree hardlinked,
# plus this task's kernel edits). Arm = fidelity + profiling level: lofi2 lofi1 lofi0 hifi2 hifi0
# (level 0: firmware zones only; 1: CB waits and dataflow scopes; 2: also the compute zones).
# One arm per job and per process. Output: data/t748/out_<arm>. Kernel cache: data/t748/jit_L<level>.
# Ends itself by T748_BUDGET s (default 540). SIGTERM (a preempt) interrupts pytest so the mesh closes; a job can
# be run again (the kernel cache stays on disk).
set -o pipefail
J=${1:?arm}
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t748; D=$P/tt-project/t748; R=/home/smarton/fasth3/data/t748
T0=$(date +%s); END=$((T0 + ${T748_BUDGET:-540}))
say() { echo "[t748 $(date +%H:%M:%S)] $*"; }
case $J in
  lofi2) F=lofi; L=2 ;; lofi1) F=lofi; L=1 ;; lofi0) F=lofi; L=0 ;;
  hifi2) F=hifi2; L=2 ;; hifi0) F=hifi2; L=0 ;;
  *) say "unknown arm $J"; exit 2 ;;
esac
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { say "/home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { say "~/fasth3/data ${gb}G"; exit 5; }
[ -s $D/STAGED ] && [ "$(cat $W/T748_STAGED 2>/dev/null)" = "$(cat $D/STAGED)" ] || { say "staged tree stamp mismatch"; exit 4; }
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit_L$L TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1
unset TT_METAL_WATCHER TT_METAL_DPRINT_CORES TT_METAL_STREAMING_PROFILER TT_METAL_PROFILER_SYNC \
  TT_METAL_DEVICE_PROFILER_DISPATCH TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_KERNEL_PREWARM \
  TT_METAL_DEVICE_PROFILER_NOC_EVENTS TT_METAL_PROFILER_SUM TT_METAL_PROFILER_ACCUMULATE \
  TT_METAL_PROFILER_TRACE_TRACKING TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES TT_METAL_MEM_PROFILER
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $W/conftest.py $W/pytest.ini $D/test_t748_drive.py \
  $W/tt_metal/hw/inc/api/debug/t748_prof.hpp $W/tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py; do
  [ -r $f ] || { say "missing $f"; exit 3; }
done
# the profiling level is a header of the staged tree (the kernel build hashes its includes)
LV=$W/tt_metal/hw/inc/api/debug/t748_level.hpp
printf '#pragma once\n#define T748_LEVEL %s\n' $L > $LV.tmp && mv $LV.tmp $LV || { say "cannot write $LV"; exit 3; }
OUT=$R/out_$J; rm -rf $OUT; mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT; export HOME=$OUT/home
export T748_FIDELITY=$F T748_OUT=$OUT T748_ITERS=${T748_ITERS:-2}
CSV=$W/generated/profiler/.logs/profile_log_device.csv; rm -rf $W/generated/profiler
DRV=$W/tests/nightly/blackhole/sdpa/test_t748_drive.py; cp $D/test_t748_drive.py $DRV
child=
trap 'rm -f $DRV' EXIT
trap 'say "SIGTERM: interrupting pytest"; [ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
say "arm $J (fidelity $F, level $L, iters $T748_ITERS) on $(hostname -s), tree $(cat $W/T748_STAGED), chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$")"

left=$((END - $(date +%s)))
timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv \
  -p no:cacheprovider --timeout=$((left - 45)) "$DRV::test_t748_sdpa" > >(tee -a $OUT/$J.log) 2>&1 &
child=$!; wait $child; rc=$?
while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
child=
grep -hE "\[t748|FATAL|Error|error:|FAILED|PASSED|Traceback|TDP|rofiler|too large|exceed" $OUT/$J.log 2>/dev/null \
  | grep -v "deprecated" | cut -c1-400 | head -200 > $OUT/key.txt
if [ -s $CSV ]; then mv $CSV $OUT/profile_log_device.csv; say "profiler CSV $(du -h $OUT/profile_log_device.csv | cut -f1)"; else say "no profiler CSV"; fi
[ $rc = 0 ] && [ -s $OUT/profile_log_device.csv ] && [ -s $OUT/driver.json ] && touch $OUT/complete
say "chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$") after"
say "arm $J rc=$rc after $(( $(date +%s) - T0 )) s"
exit $rc
