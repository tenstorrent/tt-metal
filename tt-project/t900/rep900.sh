#!/bin/bash
# t900 blx04 broker job (from t873's ab873.sh): unprofiled call time of sparse_ring_sdpa on real Sol masks at the
# 10 s shape (9600 rows a device, logical 73419), by trace replay, one kernel arm per pytest session:
#   base  ltx-rt with #871's two commits (main's pooled-entry bias, the row-max cut)   } #904: old against new,
#   c1    base with #904's member-table cut                                             } output md5 per case
#   ltx   origin/ltx-rt's kernels on its own host build: #905 step 1, against #874's model (16.8 / 12.8 / 11.76 ms)
# 2 blocks of 30 replays an arm = 60 replays an arm and mask; order ltx base c1 c1 base ltx.
# Output: /home/smarton/fasth3/data/t900/rep/b<i>_<arm>/{results.jsonl,run.log,done}. A rerun skips finished blocks
# and cases. Ends itself before 600 s. Exit 0: every block done; 7: blocks left, none failed; else the pytest rc.
set -o pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t900; R=/home/smarton/fasth3/data/t900
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
PLAN=${T900_REP_PLAN:-ltx base c1 c1 base ltx}
CASES=sparse:sol:s1l0,sparse:sol:s1l48,sparse:sol:s5l24
MASKS=/home/smarton/fasth3/data/t764/masks
JEND=$(( $(date +%s) + 570 )); J=${TT_DEVICE_MCP_JOB_TAG%%-*}; J=${J:-$$}
for m in step1_layer0 step1_layer48 step5_layer24; do
  [ -r $MASKS/f243/mask_sol_$m.npz ] || { echo "[t900] missing mask $m"; exit 3; }
done
source $G/python_env/bin/activate
LD0=$LD_LIBRARY_PATH
unset CI TT_METAL_DEVICE_PROFILER T767_PROF TT_METAL_PROFILER_DIR TT_METAL_WATCHER
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HOME=$R/home
export T767_MASKS=$MASKS T767_ROWS=9600 T767_LOGICAL_N=73419 T767_CASES=$CASES T873_REPS=30 T873_AB=$D
mkdir -p $R/tmp $R/home $R/rep; cd $R || exit 3
trap 'exit 143' TERM INT
left() { echo $(( JEND - $(date +%s) )); }
log() { echo "[t900 $(date -u +%T)] $*" | tee -a $R/rep/rep900.log; }
rc=0; miss=; i=0
for a in $PLAN; do
  i=$((i + 1)); out=$R/rep/b${i}_$a
  [ -e $out/done ] && continue
  case $a in
    ltx) W=$G/tt-project/worktrees/t764; T=$R/tree_ltx;;
    *)   W=$G/tt-project/worktrees/t900; T=$R/tree;;
  esac
  S=$R/snap/$a; DRV=$T/tests/nightly/blackhole/sdpa/test_t900_replay.py
  [ -d $S/$KS ] && cmp -s $D/test_t900_replay.py $DRV || { log "arm $a: no runtime root or a stale driver: run prep900.sh"; exit 3; }
  need=130; [ -e $R/jit_$a/warm ] || need=230
  if [ -n "$miss" ] || [ $(left) -lt $need ]; then miss="$miss b${i}_$a"; continue; fi
  mkdir -p $out
  export LD_LIBRARY_PATH=$W/build_Release/lib${LD0:+:$LD0} PYTHONPATH=$T:$W/ttnn:$W/tools
  export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S TT_METAL_CACHE=$R/jit_$a
  t0=$(date +%s); lim=$(( $(left) - 20 )); [ $lim -le 300 ] || lim=300
  export T767_OUT=$out T767_DEADLINE=$((t0 + lim - 30))
  log "block b${i}_$a job $J: kernels $(cut -c1-11 $S/KERNELS) host $W limit ${lim}s"
  timeout --foreground -k 10 $((lim + 10)) python -u -m pytest -c $T/pytest.ini --rootdir=$T -sv -p no:cacheprovider \
    --timeout=$lim $DRV 2>&1 | tee -a $out/run.log; prc=${PIPESTATUS[0]}
  todo=$(grep -a '^T767_LEFT=' $out/run.log | tail -1 | cut -d= -f2)
  if [ "$prc" = 0 ] && grep -aq '^T767_LEFT=' $out/run.log && [ -z "$todo" ]; then
    echo "j$J" > $out/done; touch $R/jit_$a/warm
    log "block b${i}_$a done in $(( $(date +%s) - t0 ))s"
  else
    [ "$prc" = 0 ] || rc=$prc
    miss="$miss b${i}_$a"
    log "block b${i}_$a not done: rc=$prc left='$todo' $(grep -am1 -E 'Error|FAILED|Timeout|Traceback' $out/run.log | cut -c1-200)"
  fi
done
[ -z "$miss" ] || [ $rc != 0 ] || rc=7
log "T900_REP_LEFT=$miss"
echo "T900_EXIT=$rc"; exit $rc
