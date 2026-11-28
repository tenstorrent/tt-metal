#!/bin/bash
# t873 blx04 broker job: the unprofiled A/B of the cross-chip row-block swap in the sparse ring SDPA call at the 10 s
# shape (coordinator update 16:16 PST 11-27; the profiled arms run on exabox, exa873.sh). No profiler here.
# Arms are kernel packs (mkpack873.py): cut = swap on (#840's control), nsw = swap off. The swap count is a kernel
# compile-time value, so an arm is one pytest session on its own runtime root; the sessions run as blocks in the order
# T873_PLAN (cut nsw nsw cut, then cut nsw while time is left), each with T873_REPS timed replays a case.
#   block i of arm a: $R/ab/b<i>_<a>/results.jsonl, marker `done` (a later job after a preempt skips finished blocks)
# The job ends itself before 600 s; fewer than T873_MIN blocks done: exit 75 (T873_AB_LEFT= names them).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
R=/home/smarton/fasth3/data/t873
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t767         # #767's built tree, read only: host libraries
T=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t873/run767  # own worktree, same sources: pytest root, driver
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
PLAN=${T873_PLAN:-cut nsw nsw cut cut nsw}; MIN=${T873_MIN:-4}
CASES=${T873_CASES:-sparse:sol:s5l24,sparse:sol:t100s5l24,sparse:rand0.1,sparse:rand0.4,sparse:rand1.0}
JEND=$(( $(date +%s) + 570 )); J=${TT_JOB_ID:-$$}
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $D/test_t873_profile.py $D/fasth3_ab.py \
  $R/masks/f243/mask_sol_step5_layer24.npz; do [ -r $f ] || { echo "[t873] missing $f"; exit 3; }; done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HOME=$R/home
export T767_MASKS=$R/masks T767_ROWS=9600 T767_LOGICAL_N=73419 T767_CASES=$CASES T873_REPS=${T873_REPS:-20} T873_AB=$D
unset CI TT_METAL_DEVICE_PROFILER T767_PROF TT_METAL_PROFILER_DIR TT_METAL_WATCHER
mkdir -p $R/tmp $R/home $R/ab; cd $R || exit 3
DRV=$T/tests/nightly/blackhole/sdpa/test_t873_b${J}_profile.py
trap 'rm -f $DRV' EXIT
trap 'exit 143' TERM INT
left() { echo $((JEND - $(date +%s))); }
log() { echo "[t873] $*" | tee -a $R/ab/ab873.log; }
log "job $J host=$(hostname -s) plan='$PLAN' reps=$T873_REPS $(date -u '+%F %T') UTC load=$(cut -d' ' -f1-3 /proc/loadavg)"
i=0; ndone=0; miss=; rc=0
for a in $PLAN; do
  i=$((i + 1)); out=$R/ab/b${i}_$a
  if [ -e $out/done ]; then ndone=$((ndone + 1)); continue; fi
  S=$R/snap/$a; [ -d $S/$KS ] || { log "no runtime root $S"; exit 3; }
  need=110; [ -e $R/jit_$a/warm ] || need=200   # an arm's first session compiles its kernels
  if [ "$(left)" -lt $need ] || [ -n "$miss" ]; then miss="$miss b${i}_$a"; continue; fi
  export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S TT_METAL_CACHE=$R/jit_$a
  lim=$(( $(left) - 20 )); [ $lim -le 300 ] || lim=300; t0=$(date +%s)
  mkdir -p $out $TT_METAL_CACHE; cp $D/test_t873_profile.py $DRV
  export T767_OUT=$out T767_DEADLINE=$((t0 + lim - 30))
  log "block $i arm=$a lim=$lim s left=$(left) s load=$(cut -d' ' -f1-3 /proc/loadavg)"
  timeout --foreground -k 10 $((lim + 10)) python -u -m pytest -c $T/pytest.ini --rootdir=$T -sv -p no:cacheprovider \
    --timeout=$lim $DRV 2>&1 | tee -a $out/run.log; prc=${PIPESTATUS[0]}
  rm -f $DRV
  log "block $i arm=$a rc=$prc $(( $(date +%s) - t0 )) s rows=$(grep -c . $out/results.jsonl 2>/dev/null)"
  if [ "$prc" = 0 ] && [ -z "$(grep -a '^T767_LEFT=' $out/run.log | tail -1 | cut -d= -f2)" ]; then
    echo j$J > $out/done; touch $R/jit_$a/warm; ndone=$((ndone + 1))
  else
    [ "$prc" = 0 ] || rc=$prc; miss="$miss b${i}_$a"
  fi
done
log "job $J ends: $ndone blocks done, left: ${miss# }"
echo "T873_AB_LEFT=${miss# }"
[ $rc = 0 ] || { echo "T873_AB_EXIT=$rc"; exit $rc; }
[ $ndone -ge $MIN ] || { echo "T873_AB_EXIT=75"; exit 75; }
echo "T873_AB_EXIT=0"; exit 0
