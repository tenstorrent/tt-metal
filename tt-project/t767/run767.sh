#!/bin/bash
# t767 blx04 broker job: sparse ring SDPA op timings (test_t767_profile.py) or nightly tests on one kernel snapshot.
#   run767.sh <snapshot> <rows[:logical_n]> <cases> [tag]    timings; results: $R/out_<snapshot>_<tag>/results.jsonl (appended)
#   run767.sh <snapshot> pytest <tag> <test id or -k args...>    nightly tests of the worktree against the snapshot
# A job ends before 600 s (T767_BUDGET 570); timing cases left over are printed as T767_LEFT= for the next job.
set -o pipefail
SNAP=${1:?snapshot}; ROWS=${2:?rows|pytest}
R=/home/smarton/fasth3/data/t767; D=/home/smarton/fasth3/tt-metal/tt-project/t767
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t767; S=$R/snap/$SNAP
T0=$(date +%s); END=$((T0 + ${T767_BUDGET:-570}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "[t767] /home at ${use}%"; exit 5; }
# README rule off blx01: /home at most 85% used (above) and 150 GB free; this task's own data at most 20 GB. (The older
# runners' 700 GB cap on all of ~/fasth3/data failed job 697: that folder sits at about 924 GB, mostly older tasks' caches.)
free=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 150 ] || { echo "[t767] /home ${free}G free"; exit 5; }
gb=$(timeout 60 du -sxBG $R 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 20 ] || { echo "[t767] $R ${gb}G"; exit 5; }
[ -d $S/ttnn ] || { echo "[t767] no snapshot $S"; exit 3; }
[ "$(cat $S/SNAP_BUILD)" = "$(cat $D/COMMIT.build)" ] || { echo "[t767] snapshot $SNAP is of build $(cat $S/SNAP_BUILD), the tree is built at $(cat $D/COMMIT.build)"; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so; do [ -r $f ] || { echo "[t767] missing $f"; exit 3; }; done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp
export TT_METAL_CACHE=$R/jit_$SNAP
CSV=
case $SNAP in prof*)  # stage timing through the DRAM device profiler (t767_prof.hpp marks in the snapshot)
  export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 T767_PROF=1 TT_METAL_PROFILER_DIR=$R/profiler_$SNAP
  unset TT_METAL_WATCHER TT_METAL_DPRINT_CORES TT_METAL_STREAMING_PROFILER TT_METAL_PROFILER_SYNC \
    TT_METAL_DEVICE_PROFILER_DISPATCH TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_KERNEL_PREWARM \
    TT_METAL_DEVICE_PROFILER_NOC_EVENTS TT_METAL_PROFILER_SUM TT_METAL_PROFILER_ACCUMULATE \
    TT_METAL_PROFILER_TRACE_TRACKING TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES TT_METAL_MEM_PROFILER
  CSV=$TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv; mkdir -p $TT_METAL_PROFILER_DIR/.logs; rm -f $CSV;;
esac
unset CI
T=$W/tests/nightly/blackhole/sdpa
if [ "$ROWS" = pytest ]; then
  TAG=${3:?tag}; shift 3; OUT=$R/out_${SNAP}_$TAG; ARGS=("$@")
else
  TAG=${4:-r$ROWS}; OUT=$R/out_${SNAP}_$TAG; DRV=$T/test_t767_profile.py
  case $ROWS in *:*) export T767_LOGICAL_N=${ROWS#*:}; ROWS=${ROWS%:*};; esac
  export T767_ROWS=$ROWS T767_CASES=${3:?cases} T767_OUT=$OUT T767_DEADLINE=$((END - 45))
  cp $D/test_t767_profile.py $DRV; trap 'rm -f $DRV' EXIT; ARGS=("$DRV")
fi
mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
export HOME=$OUT/home
left=$((END - $(date +%s)))
echo "[t767] snap=$SNAP tag=$TAG args=${ARGS[*]} cases=${T767_CASES:-} host=$(hostname) build=$(cat $S/SNAP_BUILD) $(date '+%F %T %Z')" | tee -a run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "${ARGS[@]}" 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t767] snap $SNAP tag $TAG rc=$prc $(date '+%F %T %Z')" | tee -a run.log
if [ -n "$CSV" ]; then if [ -s $CSV ]; then mv $CSV $OUT/profile_log_device.csv; echo "[t767] profiler CSV $(du -h $OUT/profile_log_device.csv | cut -f1)"; else echo "[t767] no profiler CSV"; fi; fi
if [ "$prc" = 0 ]; then echo "T767_EXIT=0"; exit 0; fi
echo "T767_EXIT=$prc"; exit $prc
