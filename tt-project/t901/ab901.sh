#!/bin/bash
# t901 blx04 broker job (no profiler): the plan cache's device tests, then the unprofiled timing A/B of the sparse ring
# SDPA call at the 10 s shape (test_t901_ab.py: no plan / plan built / plan reused), then the balance regression tests.
# A block that ended clean leaves $R/ab/<block>/done, so a later job (after a preempt, or when 570 s ran out) skips it.
# The job ends itself before 600 s; a block left: exit 75 (T901_AB_LEFT= names them).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
R=/home/smarton/fasth3/data/t901
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t901   # this task's built tree: host libraries, kernels, tests
N=tests/nightly/blackhole/sdpa/test_sparse_ring_sdpa.py
MASK=/home/smarton/fasth3/data/t764/masks/f243/mask_sol_step5_layer24.npz
JEND=$(( $(date +%s) + 570 )); J=${TT_JOB_ID:-$$}
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $D/test_t901_ab.py $D/fasth3_ab.py $MASK; do
  [ -r $f ] || { echo "[t901] missing $f"; exit 3; }; done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HOME=$R/home
export TT_METAL_RUNTIME_ROOT=$W TT_METAL_HOME=$W TT_METAL_CACHE=$R/jit
export T901_MASK=$MASK T901_AB=$D T901_REPS=${T901_REPS:-10} T901_ROUNDS=${T901_ROUNDS:-6}
unset CI TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DIR TT_METAL_WATCHER
mkdir -p $R/tmp $R/home $R/ab $R/jit; cd $R || exit 3
DRV=$W/tests/nightly/blackhole/sdpa/test_t901_b${J}_ab.py
trap 'rm -f $DRV' EXIT
trap 'exit 143' TERM INT
left() { echo $((JEND - $(date +%s))); }
log() { echo "[t901] $*" | tee -a $R/ab/ab901.log; }
log "job $J host=$(hostname -s) head=$(git -C $W rev-parse --short HEAD) $(date -u '+%F %T') UTC load=$(cut -d' ' -f1-3 /proc/loadavg)"
ndone=0; miss=; rc=0
for b in dev ab bal; do
  out=$R/ab/$b
  if [ -e $out/done ]; then ndone=$((ndone + 1)); continue; fi
  if [ "$(left)" -lt 150 ] || [ -n "$miss" ]; then miss="$miss $b"; continue; fi
  lim=$(( $(left) - 20 )); [ $lim -le 330 ] || lim=330; t0=$(date +%s); mkdir -p $out
  case $b in
    dev) ids="$W/$N::test_plan_reuse $W/$N::test_balance_masks_per_call $W/$N::test_balance_trace_masks $W/$N::test_determinism";;
    ab)  cp $D/test_t901_ab.py $DRV; ids=$DRV; export T901_OUT=$out T901_DEADLINE=$((t0 + lim - 30));;
    bal) ids="$W/$N::test_balance $W/$N::test_balance_passes";;
  esac
  log "block $b lim=$lim s left=$(left) s load=$(cut -d' ' -f1-3 /proc/loadavg)"
  timeout --foreground -k 10 $((lim + 10)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$lim $ids 2>&1 | tee -a $out/run.log; prc=${PIPESTATUS[0]}
  rm -f $DRV
  log "block $b rc=$prc $(( $(date +%s) - t0 )) s"
  if [ "$prc" = 0 ] && { [ $b != ab ] || [ -z "$(grep -a '^T901_LEFT=' $out/run.log | tail -1 | cut -d= -f2)" ]; }; then
    echo j$J > $out/done; ndone=$((ndone + 1))
  else
    [ "$prc" = 0 ] || rc=$prc; miss="$miss $b"
  fi
done
log "job $J ends: $ndone blocks done, left: ${miss# }"
echo "T901_AB_LEFT=${miss# }"
[ $rc = 0 ] || { echo "T901_AB_EXIT=$rc"; exit $rc; }
[ -z "$miss" ] || { echo "T901_AB_EXIT=75"; exit 75; }
echo "T901_AB_EXIT=0"; exit 0
