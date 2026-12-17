#!/bin/bash
# Task 2069 kz2c: kernel-zone split of sparse_ring_sdpa as forward 4 of C2S mode full calls it (243 frames 1344x768,
# first + last pictures with a voice: 10240 rows a device, logical_n 81920, k_chunk 256, HiFi2, bf16, no pooled K/V,
# the local plan of kz2c-mask.py with its block_counts). t840's tool on the staged build (91b739f8f40b, kernels =
# land2d a1a289ce44fa): marks by kz2c-prof.py, driver t840/test_t840_profile.py through kz2c_drv.py.
#   kz2c-job.sh <budget seconds>
# Units, each skipped once done: prof (marked kernels under the device profiler, one case), plain (the same case
# unprofiled: the profiler-cost reference). Exit 0 = complete, 7 = more to do (send again), 6 = failed.
# CPU before the first job: kz2c-prof.py into $X/target and kz2c-mask.py into $X/kz2c-mask.npz (see kz2c-README.txt).
set -uo pipefail
START=$(date +%s)
BUDGET=${1:?budget}
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "kz2c: budget 150..570, got $BUDGET"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
Q=/home/smarton/fasth3/data/t2069; O=$Q/out/kz2c; X=$Q/tmp/kz2c
W=$Q/tree-a1a289ce44fa; B=/home/smarton/fasth3/data/builds/91b739f8f40b; T840=/home/smarton/fasth3/tt-metal/tt-project/t840
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; K=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
PLAN=$X/kz2c-mask.npz; KMARK=$X/target/$K; S=$X/root; JIT=$Q/jit_kz2c
CASE="kept-hifi:sol:$PLAN"
for f in $W/pytest.ini $W/TREE_COMMIT $B/build_Release/lib $T840/test_t840_profile.py $T840/mkroot840.py \
         $KMARK/t767_prof.hpp $KMARK/compute/sparse_ring_streaming.hpp $PLAN $HERE/kz2c_drv.py; do
  [ -e $f ] || { echo "kz2c: missing $f"; exit 3; }
done
grep -q "T767_ADD(22, s2); T767_T0(s3);" $KMARK/compute/sparse_ring_streaming.hpp || { echo "kz2c: $KMARK lacks kz2c-prof.py's marks"; exit 3; }
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source /home/smarton/fasth3/data/t2029/unset.inc
unset TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY T767_PROF TT_METAL_PROFILER_DIR TT_METAL_WATCHER \
  TT_METAL_DPRINT_CORES TT_METAL_STREAMING_PROFILER TT_METAL_PROFILER_SYNC TT_METAL_DEVICE_PROFILER_DISPATCH \
  TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_KERNEL_PREWARM TT_METAL_DEVICE_PROFILER_NOC_EVENTS TT_METAL_PROFILER_SUM \
  TT_METAL_PROFILER_ACCUMULATE TT_METAL_PROFILER_TRACE_TRACKING TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES TT_METAL_MEM_PROFILER
mkdir -p $Q/cwd $Q/tmp $O $JIT
rm -f $O/stop
[ -e $O/complete-kz2c ] && { echo "kz2c: complete already"; exit 0; }
[ -e $O/failed-kz2c ] && { echo "kz2c: failed earlier: $(head -c 300 $O/failed-kz2c)"; exit 6; }
TRIES=$(( $(cat $O/tries-kz2c 2>/dev/null || echo 0) + 1 )); echo $TRIES > $O/tries-kz2c
[ $TRIES -le 4 ] || { echo "4 jobs did not finish both units" > $O/failed-kz2c; cat $O/failed-kz2c; exit 6; }
# The runtime root: symlinks into the build, the SDPA kernel folder swapped for the marked copy (t840's mkroot840.py).
if [ ! -d $S ]; then
  rm -rf "${S:?}.tmp"; python3 $T840/mkroot840.py $B $S.tmp $K=$KMARK && mv $S.tmp $S || { echo "kz2c: no runtime root"; exit 3; }
fi
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$S TT_METAL_RUNTIME_ROOT=$S TT_METAL_CACHE=$JIT
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp PYTHONPATH=$W:$B/ttnn:$B/tools TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export T767_ROWS=10240 T767_LOGICAL_N=81920 T767_CASES=$CASE KZ2C_PLAN=$PLAN
JDL=$((START + BUDGET - 30))
if [ -n "${BROKER_JOB_DEADLINE:-}" ] && [ $((BROKER_JOB_DEADLINE - 30)) -lt $JDL ]; then JDL=$((BROKER_JOB_DEADLINE - 30)); fi
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "KZ2C AICLK $1 $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ') load $(cut -d' ' -f1-3 /proc/loadavg) $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; }
aiclk "start try $TRIES job $JOB"
done_unit() { [ -s $O/$1/results.jsonl ] && { [ $1 = plain ] || ls $O/$1/profile_log_device.*.csv.gz >/dev/null 2>&1; }; }

sess() {  # sess <unit>: one pytest session, the case's row in $O/<unit>/results.jsonl
  local u=$1 out=$O/$1 t0 left prc CSV= z
  t0=$(date +%s); left=$((JDL - t0)); mkdir -p $out
  unset TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY T767_PROF TT_METAL_PROFILER_DIR
  if [ $u = prof ]; then
    export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 T767_PROF=1 TT_METAL_PROFILER_DIR=$Q/tmp/kz2c_profiler
    CSV=$TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv; mkdir -p $TT_METAL_PROFILER_DIR/.logs; rm -f $CSV
    echo "{\"session\": \"j$JOB.$t0\"}" >> $out/prof_order.jsonl
  fi
  export T767_OUT=$out T767_DEADLINE=$((JDL - 5))
  echo "kz2c: unit $u, $left s left, jit $(ls $JIT 2>/dev/null | wc -l) entries"
  (
    cd $Q/cwd
    exec nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini \
      --rootdir=$W -p conftest -sv -p no:cacheprovider $HERE/kz2c_drv.py --timeout=$((left + 20)) >> $out/run.log 2>&1
  ) &
  local pid=$!
  wait $pid; prc=$?
  [ -e $O/stop ] && { wait $pid; prc=$?; }   # SIGTERM: the session ends by its own deadline, the device closes
  if [ -n "$CSV" ]; then
    if [ -s $CSV ]; then
      z=$out/profile_log_device.j$JOB.$t0.csv.gz
      LC_ALL=C grep -a -E '^ARCH|^PCIe|T767|-KERNEL' $CSV | gzip -1 > $z; rm -f $CSV
      echo "kz2c: profiler CSV $(stat -c %s $z) bytes gzipped"
    fi
    # a profiled session without its row or its CSV is moved aside whole, so the reducer sees only complete sessions
    done_unit prof || mv $out $O/prof.failed.j$JOB.$t0
  fi
  echo "kz2c: unit $u rc=$prc $(( $(date +%s) - t0 )) s, rows $(grep -c . $out/results.jsonl 2>/dev/null || echo 0)"
  return $prc
}

for u in prof plain; do
  done_unit $u && continue
  [ -e $O/stop ] && break
  left=$((JDL - $(date +%s)))
  # prof: 229 s for one cold profiled case in t840 (device open and close included); plain: cold too (other kernels)
  need=$([ $u = prof ] && echo 300 || echo 200)
  [ $left -ge $need ] || { echo "kz2c: unit $u needs $need s, $left s left"; break; }
  sess $u
done
aiclk "end"
for u in prof plain; do
  f=$(ls -t $O/$u/run.log $O/prof.failed.*/run.log 2>/dev/null | head -1)
  [ -n "$f" ] && grep -n -m 3 -E "Traceback|Error|FAILED|refus" $f | cut -c1-300
done
grep -h -o '"case": "[^"]*"\|"op_ms": [0-9.]*\|"wall_s": [0-9.]*' $O/prof/results.jsonl $O/plain/results.jsonl 2>/dev/null | paste -sd' ' | cut -c1-600
if done_unit prof && done_unit plain; then echo "$JOB" > $O/complete-kz2c; echo "kz2c: complete"; exit 0; fi
[ -e $O/stop ] && exit 7
L=$(ls -t $O/*/run.log $O/prof.failed.*/run.log 2>/dev/null | head -1)
[ -n "$L" ] || exit 7
echo "---- last 20 lines of $L"; tail -n 20 $L | cut -c1-400
if grep -q -E "Failed: Timeout \(>" $L; then   # a cold session that did not fit (kernels now on disk): send again, at most 3 times
  TO=$(( $(cat $O/timeouts-kz2c 2>/dev/null || echo 0) + 1 )); echo $TO > $O/timeouts-kz2c
  [ $TO -lt 3 ] && exit 7
  echo "3 jobs ran into the time limit inside one session" > $O/failed-kz2c; exit 6
fi
if grep -q -E "Traceback|FAILED|\[t840\] case .* failed" $L; then
  ERRS=$(( $(cat $O/errors-kz2c 2>/dev/null || echo 0) + 1 )); echo $ERRS > $O/errors-kz2c
  if [ $ERRS -ge 2 ]; then
    { echo "two jobs ended with an error; first error line of the last:"; grep -n -m 1 -E "Traceback|Error|FAILED" $L | cut -c1-300; } > $O/failed-kz2c
    exit 6
  fi
fi
exit 7
