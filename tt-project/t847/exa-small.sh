#!/bin/bash
# exa-small.sh: exabox device job of task #847 for tt-project/exabox/submit.sh (runs on the node inside
# fh-job.sbatch): the device-profiler run of one H3 DiT block at 9216 rows per device with test_t847_small.py
# (the small step kernels: RMS norms, modulation gathers, head split and merge), then the same block timed
# without the profiler. Pattern of tt-project/t806/exa-ops.sh.
# Submit with --with tt-project/t847/test_t847_small.py --with tt-project/t847/sum847.py.
# Items, one pytest each: profile_tilerow (the served modulation path), time_tilerow, and profile_token (the
# per-token modulation path) only when profile_tilerow did not complete. A profile that completed has
# <run folder>/<item>/small.complete and programs.json (the table), a timing time.complete and time.json.
# Exit 0 when a profile completed, else 6.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[t847] tree or weights not ready"; exit 3; }
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY \
  MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_TO_OUT_MM_FIDELITY MINIMAX_H3_FF_DOWN_MM_FIDELITY \
  TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_SUM TT_METAL_PROFILER_ACCUMULATE TT_METAL_PROFILE_PERF_COUNTERS \
  TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_PROFILER_DIR
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $TMPDIR; export TMPDIR HOME=$FH_OUT/home
for f in test_t847_small.py sum847.py; do [ -r $FH_OUT/$f ] || { echo "[t847] no $f in the run folder (submit it with --with)"; exit 3; }; done
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_small.py
cp $FH_OUT/test_t847_small.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
item() {  # <profile|time> <tilerow 1|0> <folder>: one pytest; returns 0 when the item completed
  local mode=$1 OUT=$FH_OUT/$3 left=$((FH_DEADLINE - $(date +%s))) LOG prc csv
  [ $left -ge 150 ] || { echo "[t847] $left s left: $3 not started"; return 1; }
  mkdir -p $OUT; LOG=$OUT/run.log; rm -f $OUT/*.complete
  export T847_MODE=$mode T847_TILEROW=$2 T847_ROWS=${T847_ROWS:-9216} T847_OUT=$OUT
  unset TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_SUM TT_METAL_PROFILE_PERF_COUNTERS TT_METAL_PROFILER_MID_RUN_DUMP \
    TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY TT_METAL_PROFILER_DIR
  if [ $mode = profile ]; then
    rm -rf $OUT/prof  # the profiler appends to an old csv
    export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_SUM=1 TT_METAL_PROFILE_PERF_COUNTERS=0 \
      TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 TT_METAL_PROFILER_DIR=$OUT/prof
  fi
  echo "[t847] $3 host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s" | tee -a $LOG
  # pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
  (cd $OUT && timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 60)) "$DRV" -k "test_t847_small and 4x8sp1") 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
  # host only: the csv into the program table, then pack the csv (with under 45 s left: after the fetch, by hand)
  if [ $mode = profile ] && [ -e $OUT/small.complete ] && [ $((FH_DEADLINE - $(date +%s))) -ge 45 ]; then
    csv=$(ls $OUT/prof/.logs/profile_log_device.csv $OUT/prof/profile_log_device.csv 2>/dev/null | head -1)
    if [ -n "$csv" ] && python $FH_OUT/sum847.py "$csv" $OUT/profile.json $OUT/programs.json 2>&1 | tee -a $LOG; then gzip -1 -f "$csv"; else rm -f $OUT/small.complete; fi
  fi
  echo "[t847] $3 rc=$prc done=$(ls $OUT/*.complete 2>/dev/null | wc -l) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC" | tee -a $LOG
  ls $OUT/*.complete > /dev/null 2>&1
}
ok=0
item profile 1 profile_tilerow && ok=1
item time 1 time_tilerow
[ $ok = 1 ] || { item profile 0 profile_token && ok=1; }
echo "T847_EXIT=$(((1 - ok) * 6))"; exit $(((1 - ok) * 6))
