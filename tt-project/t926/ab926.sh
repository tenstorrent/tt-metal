#!/bin/bash
# t926 blx04 broker job (from t873's ab873.sh): the unprofiled per-call A/B of the sparse ring SDPA's balance planning.
# One case (Sol mask step 5, layer 24, 10 s shape), T926_REPS timed trace replays a block. Arms (each block is one
# python process with its own kernel cache $R/cache-<arm>; the factory reads the switches when it builds the program):
#   serial   TT_T926_PLAN_SERIAL=1      the planning on one core a chip (the old way)
#   group5   no switch                  per head group on the group's first core, slack 5 (the new default)
#   group0   TT_T926_STATIC_SLACK=0     the same with the fixed-split slack 0
#   group3   TT_T926_STATIC_SLACK=3
#   group10  TT_T926_STATIC_SLACK=10
# Blocks run in the order of T926_PLAN, repeated T926_ROUNDS times (3 rounds: 15 blocks). A finished block is a line of
# $R/ab/results.jsonl that starts {"arm": "<arm>", "round": <r>,; a later job skips those. The job runs the blocks that
# fit before its own deadline (570 s after the start) and then ends. Exit codes: 0 all blocks done; 75 fewer than
# T926_MIN blocks done in all; 7 at least T926_MIN but not all, or a cold-compile block timed out (progress kept);
# 6 a block failed; 3 a file is missing. No timeout wrapper: pytest's --timeout ends a block, the broker's 600 s is the
# last guard. The python process gets its own TERM (the driver closes the mesh).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
R=/home/smarton/fasth3/data/t926
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t926
PLAN=${T926_PLAN:-serial group5 group0 group3 group10}; ROUNDS=${T926_ROUNDS:-3}; MIN=${T926_MIN:-10}
MASK=/home/smarton/fasth3/data/t873/masks/f243/mask_sol_step5_layer24.npz
JEND=$(( $(date +%s) + 570 )); J=${TT_JOB_ID:-$$}
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $D/COMMIT.t926 $W/pytest.ini $D/test_t926_percall.py \
  $D/fasth3_ab.py $MASK; do [ -r $f ] || { echo "[t926] missing $f"; exit 3; }; done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W TT_METAL_RUNTIME_ROOT=$W
export PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HOME=$R/home
export T767_ROWS=9600 T767_LOGICAL_N=73419 T926_MASK=$MASK T926_OUT=$R/ab T926_AB=$D T926_REPS=${T926_REPS:-20} T926_JOB=$J
unset CI TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DIR TT_METAL_WATCHER TT_METAL_CACHE T767_PROF
mkdir -p $R/tmp $R/home $R/ab/logs || exit 3
cd $R || exit 3
DRV=$W/tests/nightly/blackhole/sdpa/test_t926_b${J}_percall.py
trap 'rm -f $DRV' EXIT
trap 'exit 143' TERM INT
left() { echo $((JEND - $(date +%s))); }
log() { echo "[t926] $*" | tee -a $R/ab/ab926.log; }
finished() { grep -qF "{\"arm\": \"$1\", \"round\": $2," $R/ab/results.jsonl 2>/dev/null; }
arm_env() {  # the arm's own switches; none of the others stay set
  unset TT_T926_PLAN_SERIAL TT_T926_STATIC_SLACK
  case $1 in
    serial) export TT_T926_PLAN_SERIAL=1;;
    group5) ;;
    group0) export TT_T926_STATIC_SLACK=0;;
    group3) export TT_T926_STATIC_SLACK=3;;
    group10) export TT_T926_STATIC_SLACK=10;;
    *) log "unknown arm $1"; exit 3;;
  esac
}
built=$(cat $D/COMMIT.t926)
log "job $J host=$(hostname -s) plan='$PLAN' x$ROUNDS reps=$T926_REPS build=$W head=$(git -C $W rev-parse --short HEAD) built=${built:0:11} src_changes_since_build=$(git -C $W diff --name-only $built -- ttnn/cpp tt_metal 2>/dev/null | wc -l) $(date -u '+%F %T') UTC load=$(cut -d' ' -f1-3 /proc/loadavg)"
total=0; ndone=0; ran=0; nfail=0; miss=; tmo=0
for r in $(seq 1 $ROUNDS); do
  for a in $PLAN; do
    total=$((total + 1))
    if finished $a $r; then ndone=$((ndone + 1)); continue; fi
    need=90; [ -e $R/cache-$a/warm ] || need=200   # an arm's first block compiles its kernels
    if [ "$(left)" -lt $need ] || [ $nfail -ge 2 ] || [ $tmo = 1 ]; then miss="$miss r${r}_$a"; continue; fi
    arm_env $a
    export TT_METAL_CACHE=$R/cache-$a T926_ARM=$a T926_ROUND=$r
    lim=$(( $(left) - 20 )); [ $lim -le 300 ] || lim=300; t0=$(date +%s)
    mkdir -p $TT_METAL_CACHE; cp $D/test_t926_percall.py $DRV
    log "block r$r arm=$a lim=$lim s left=$(left) s load=$(cut -d' ' -f1-3 /proc/loadavg) switches='$(env | grep '^TT_T926_' | tr '\n' ' ')'"
    python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$lim $DRV \
      2>&1 | tee -a $R/ab/logs/r${r}_$a.log; prc=${PIPESTATUS[0]}
    rm -f $DRV; ran=$((ran + 1)); el=$(( $(date +%s) - t0 ))
    if finished $a $r; then
      log "block r$r arm=$a rc=$prc $el s ok"
      touch $R/cache-$a/warm; ndone=$((ndone + 1))
      [ "$prc" = 0 ] || log "block r$r arm=$a: pytest exit $prc after the block was recorded"
    else
      log "block r$r arm=$a rc=$prc $el s NOT recorded"
      miss="$miss r${r}_$a"
      if [ $el -ge $((lim - 10)) ]; then tmo=1; log "block r$r arm=$a ran to its time limit (cold compile?): the caches stay, the next job goes on"
      else nfail=$((nfail + 1)); fi
    fi
  done
done
log "job $J ends: $ndone of $total blocks done, $ran run here, left: ${miss# }"
echo "T926_AB_LEFT=${miss# }"
[ $nfail = 0 ] || { echo "T926_AB_EXIT=6"; exit 6; }
[ $ndone -lt $total ] || { echo "T926_AB_EXIT=0"; exit 0; }
[ $tmo = 1 ] || [ $ndone -ge $MIN ] || { echo "T926_AB_EXIT=75"; exit 75; }
echo "T926_AB_EXIT=7"; exit 7
