#!/bin/bash
# t697 device job, run by blx06's broker (preemptable, -t 1400). Measurement only: 10Eros H3 as sulphur serves it.
# Usage: run697.sh <smoke|cold|base|base8k|base2|prof|names>. Ends itself by T697_BUDGET s (default 1180).
# SIGTERM (a preempt) interrupts pytest so the mesh closes; every job can be run again (caches stay on disk).
set -o pipefail
J=${1:?job}
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t697; D=$P/tt-project/t697; R=/home/smarton/fasth3/data/t697
T0=$(date +%s); END=$((T0 + ${T697_BUDGET:-1180}))
say() { echo "[t697 $(date +%H:%M:%S)] $*"; }
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { say "/home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { say "~/fasth3/data ${gb}G"; exit 5; }
[ -s $D/COMMIT ] && [ "$(cat $W/T697_COMMIT 2>/dev/null)" = "$(cat $D/COMMIT)" ] || { say "tree commit stamp mismatch"; exit 4; }
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
# the served worker's env (sulphur ltx_server/config.py worker-env builder); TT_DIT_CACHE_VERIFY left out (load time only)
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache/eros TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1
export TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE \
  $D/test_t697_drive.py; do [ -r $f ] || { say "missing $f"; exit 3; }; done
OUT=$R/out_$J; rm -rf $OUT; mkdir -p $OUT/home $R/tmp $R/dit_cache/eros; cd $OUT; export HOME=$OUT/home T697_OUT=$OUT
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t697_drive.py; cp $D/test_t697_drive.py $DRV
child=; cap=
trap 'rm -f $DRV' EXIT
trap 'say "SIGTERM: interrupting pytest"; [ -n "$child" ] && kill -INT $child 2>/dev/null' TERM
pw() { cat /sys/class/tenstorrent/tenstorrent!*/device/hwmon/hwmon*/power1_max 2>/dev/null | sort | uniq -c | tr '\n' ' '; }
say "job $J on $(hostname -s), tree $(cat $W/T697_COMMIT), chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$"), power1_max [uW] before: $(pw)"

run() { # run <test> <log name>: one pytest process, interrupted (mesh closed) 30 s before the job's end
  local test=$1 log=$2 left=$((END - $(date +%s))) rc
  [ $left -gt 120 ] || { say "no time left for $log"; return 9; }
  say "start $log ($left s left)"
  T697_END=$((END - 60)) timeout --foreground -s INT -k 20 $((left - 30)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv \
    -p no:cacheprovider --timeout=$((left - 45)) "$DRV::$test" > >(tee -a $OUT/$log.log) 2>&1 &
  child=$!; echo $child > $OUT/$log.pid; wait $child; rc=$?
  while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
  child=
  say "end $log rc=$rc"
  return $rc
}
capture_start() { # tracy-capture as the tt-profiler skill writes it, on a free port
  port=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
  (cd $W && exec ./build/tools/profiler/bin/tracy-capture -o $OUT/$1.tracy -f -p $port) > $OUT/capture_$1.log 2>&1 &
  cap=$!
  say "tracy-capture pid $cap port $port"
}
capture_end() { # the capture tool saves and exits once the client disconnects
  timeout 150 tail --pid=$cap -f /dev/null; kill $cap 2>/dev/null; cap=
  say "capture file: $(ls -la $OUT/$1.tracy 2>&1 | cut -c1-120)"
}

watch() { # watch <log name>: once the test has passed, print the process's busiest threads every 30 s (state, CPU ticks).
  # Jobs 683 and 695 never exited after PASSED and left ops.csv empty: this keeps the broker's no-output timer off and
  # shows whether the profiler's teardown is draining (threads gain ticks) or stuck (all asleep).
  local log=$1 tpid py t0 t
  while [ ! -s $OUT/$log.pid ]; do sleep 2; done
  tpid=$(cat $OUT/$log.pid)
  while kill -0 $tpid 2>/dev/null && ! grep -q PASSED $OUT/$log.log 2>/dev/null; do sleep 5; done
  py=$(ps -o pid= --ppid $tpid | head -n 1 | tr -d ' '); t0=$(date +%s)
  while [ -n "$py" ] && kill -0 $py 2>/dev/null; do
    say "watch +$(( $(date +%s) - t0 ))s after PASSED: pid $py, ops.csv $(stat -c %s $OUT/ops.csv 2>/dev/null) bytes, rss $(awk '/VmRSS/ {print $2}' /proc/$py/status 2>/dev/null) kB"
    for t in /proc/$py/task/*; do
      echo "$(tr ' ' '_' < $t/comm 2>/dev/null) $(awk '{n=split($0,a,") "); split(a[n],b," "); print b[1], b[12]+b[13]}' $t/stat 2>/dev/null)"
    done | sort | uniq -c | sort -k4 -rn | head -n 10
    sleep 30
  done
}
case $J in
smoke) # the tt-profiler skill's streaming commands on a few ops, same mesh and fabric as the served model
  export TT_METAL_CACHE=$R/jit_prof
  T697_SMOKE_TAG=plain TT_METAL_STREAMING_PROFILER=1 run test_t697_smoke smoke_plain; rc1=$?
  T697_SMOKE_TAG=csv TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_OPS_CSV=$OUT/smoke_ops.csv \
    TT_METAL_STREAMING_PROFILER_ZONE_CSV=$OUT/smoke_zone.csv run test_t697_smoke smoke_csv; rc2=$?
  capture_start smoke
  T697_SMOKE_TAG=tracy TRACY_PORT=$port TTNN_OP_PROFILER=1 TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_TRACY=1 \
    TT_METAL_STREAMING_PROFILER_OPS_CSV=$OUT/smoke_tracy_ops.csv run test_t697_smoke smoke_tracy; rc3=$?
  capture_end smoke
  X=$W/build/tools/profiler/bin/tracy-csvexport
  $X -h > $OUT/csvexport_help.txt 2>&1
  $X -u $OUT/smoke.tracy > $OUT/smoke_tracy_zones.csv 2> $OUT/csvexport_zones.err
  $X -m -s ";" $OUT/smoke.tracy > $OUT/smoke_tracy_msgs.csv 2> $OUT/csvexport_msgs.err
  for f in smoke_ops.csv smoke_zone.csv smoke_tracy_ops.csv smoke_tracy_zones.csv smoke_tracy_msgs.csv; do
    say "$f: $(wc -l < $OUT/$f 2>/dev/null) lines, $(stat -c %s $OUT/$f 2>/dev/null) bytes"
  done
  {
    for f in smoke_ops.csv smoke_zone.csv smoke_tracy_ops.csv smoke_tracy_zones.csv smoke_tracy_msgs.csv; do
      echo "== $f: $(wc -l < $OUT/$f 2>/dev/null) lines, $(stat -c %s $OUT/$f 2>/dev/null) bytes"; head -3 $OUT/$f 2>/dev/null | cut -c1-700
    done
    echo "== zone CSV: rows per zone name (top 25)"
    awk -F, 'NR>2 {n[$11]++} END {for (k in n) print n[k], k}' $OUT/smoke_zone.csv 2>/dev/null | sort -rn | head -25
    echo "== zone CSV: rows per chip (PCIe slot)"
    awk -F, 'NR>2 {n[$1]++} END {for (k in n) print k ":" n[k]}' $OUT/smoke_zone.csv 2>/dev/null | sort -n | tr '\n' ' '
    echo; echo "== ops CSV: devices and call counts"
    awk -F, 'NR>1 {d[$1]++; c[$2]++} END {print length(d) " devices, " length(c) " call counts"}' $OUT/smoke_ops.csv 2>/dev/null
    awk -F, 'NR>1 {print $2}' $OUT/smoke_ops.csv 2>/dev/null | sort -n | uniq -c | head -40 | tr '\n' ';'
    echo; echo "== tracy messages naming ops: $(grep -c TT_DNN_DEVICE_OP $OUT/smoke_tracy_msgs.csv 2>/dev/null)"
    grep TT_DNN_DEVICE_OP $OUT/smoke_tracy_msgs.csv 2>/dev/null | cut -c1-260 | head -8
    echo "== tracy zones by name (top 20)"
    awk -F, 'NR>1 {n[$1]++} END {for (k in n) print n[k], k}' $OUT/smoke_tracy_zones.csv 2>/dev/null | sort -rn | head -20
    echo "== capture log tail"; tail -c 600 $OUT/capture_smoke.log 2>/dev/null | tr '\r' '\n' | tail -4 | cut -c1-300
    echo "== csvexport stderr"; head -3 $OUT/csvexport_zones.err $OUT/csvexport_msgs.err 2>/dev/null | cut -c1-300
    echo "== profiler log lines"
    grep -hiE "streaming|profiler" $OUT/smoke_*.log 2>/dev/null | grep -v "^\[t697" | sed 's/^[0-9: .-]*//' | cut -c1-260 | sort | uniq -c | sort -rn | head -30
    echo "== results"; grep -hE "FATAL|Error|Traceback|FAILED|PASSED|passed|failed" $OUT/smoke_*.log 2>/dev/null | cut -c1-300 | head -20
  } > $OUT/smoke_summary.txt 2>&1
  [ $rc2 = 0 ] && [ -s $OUT/smoke_ops.csv ] && echo ok > $OUT/streaming_ok
  [ $rc3 = 0 ] && [ -s $OUT/smoke.tracy ] && echo ok > $OUT/tracy_ok
  say "smoke rcs: plain $rc1 csv $rc2 tracy $rc3"
  rc=$((rc1 + rc2 + rc3)); [ $rc = 0 ] && echo ok > $OUT/complete
  ;;
cold) # profiler off: converts the weights into our own cache dir and compiles the kernels
  TT_METAL_CACHE=$R/jit T697_WARM=1 T697_SEEDS= run test_t697_eros cold; rc=$?
  ;;
base|base2) # baseline, profiler off: one warm gen, then seeds 0, 1, 2
  TT_METAL_CACHE=$R/jit T697_WARM=1 T697_SEEDS=0,1,2 T697_MP4=1 run test_t697_eros $J; rc=$?
  ;;
base8k) # A/B arm: 8192-byte fabric packets (the tree's own H3 4x8 test row) against the served 4352
  TT_METAL_CACHE=$R/jit T697_ROUTER=8k T697_WARM=1 T697_SEEDS=0,1,2 run test_t697_eros $J; rc=$?
  ;;
prof) # streaming profiler with the ops CSV: one warm gen, then seed 0
  TT_METAL_CACHE=$R/jit_prof TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_OPS_CSV=$OUT/ops.csv \
    T697_WARM=1 T697_SEEDS=0 run test_t697_eros prof; rc=$?
  say "ops.csv: $(wc -l < $OUT/ops.csv 2>/dev/null) lines, $(stat -c %s $OUT/ops.csv 2>/dev/null) bytes"
  ;;
prof2) # prof again with the teardown watch (jobs 683 and 695 hung after PASSED with an empty ops.csv)
  watch prof2 & wpid=$!
  TT_METAL_CACHE=$R/jit_prof TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_OPS_CSV=$OUT/ops.csv \
    T697_WARM=1 T697_SEEDS=0 run test_t697_eros prof2; rc=$?
  kill $wpid 2>/dev/null || true; wait $wpid 2>/dev/null || true
  say "ops.csv $(stat -c %s $OUT/ops.csv 2>/dev/null) bytes" ;;
names) # the same plus host op records to a Tracy capture, to name each GLOBAL CALL COUNT
  capture_start names
  TT_METAL_CACHE=$R/jit_prof TRACY_PORT=$port TTNN_OP_PROFILER=1 TT_METAL_STREAMING_PROFILER=1 \
    TT_METAL_STREAMING_PROFILER_OPS_CSV=$OUT/ops.csv T697_WARM=1 T697_SEEDS=0 run test_t697_eros names; rc=$?
  capture_end names
  say "ops.csv: $(wc -l < $OUT/ops.csv 2>/dev/null) lines, $(stat -c %s $OUT/ops.csv 2>/dev/null) bytes"
  ;;
*) say "unknown job $J"; exit 2 ;;
esac
grep -hE "\[t697|streaming profiler|denoise breakdown|VAE decode profile|_report_profile|packed sequence|FATAL|Error|error:|FAILED|PASSED|Traceback|resident_adaln|max_packet|TDP" \
  $OUT/*.log 2>/dev/null | grep -v "deprecated" | cut -c1-400 | head -400 > $OUT/key.txt
say "chips $(ls /dev/tenstorrent 2>/dev/null | grep -c "^[0-9][0-9]*$"), power1_max [uW] after: $(pw)"
say "job $J rc=$rc after $(( $(date +%s) - T0 )) s"
exit $rc
