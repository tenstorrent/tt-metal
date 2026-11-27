#!/bin/bash
# exa-ops.sh: exabox device job of task #791 for tt-project/exabox/submit.sh (runs on the node inside
# fh-job.sbatch): every item of T791_ITEMS that fits the job's time, one pytest each, with test_t791_ops.py: the
# single-op timings (ops) or the device-zone profile (profile) of one cross-chip matmul, like blx04's run791.sh.
# Submit with --with tt-project/t791/test_t791_ops.py --with tt-project/t791/prof791.py and
# --env T791_ITEMS=<mode>:<op>:<rows>[:<arm with + for ,>],... (mode ops|profile, op ff1|to_qkv|to_out|ff2|
# to_out_rp|to_out_bf8|to_out_cast8|ff1_noact, rows per device: 9216 = 10 s, 6112 = 6 s). An ops item gets T791_ITEM_S
# seconds (180) per try and resumes its search on the next try. A finished item has <run folder>/<mode>_<op>_<rows>/ops.complete
# and is skipped, so `submit.sh --repeat N` walks the list: exit 75 while items are left, 0 when all are
# complete, 6 when an item was given up after 4 jobs.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[t791] tree or weights not ready"; exit 3; }
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY \
  MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_TO_OUT_MM_FIDELITY MINIMAX_H3_FF_DOWN_MM_FIDELITY T791_ARM \
  TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_SUM TT_METAL_PROFILER_ACCUMULATE TT_METAL_PROFILE_PERF_COUNTERS \
  TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_PROFILER_DIR
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $TMPDIR; export TMPDIR HOME=$FH_OUT/home
for f in test_t791_ops.py prof791.py; do [ -r $FH_OUT/$f ] || { echo "[t791] no $f in the run folder (submit it with --with)"; exit 3; }; done
tries() { cat $1/tries 2>/dev/null || echo 0; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_ops.py
cp $FH_OUT/test_t791_ops.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
ran=0
while :; do
  pick=""; gave_up=0
  for item in ${T791_ITEMS//,/ }; do
    d=$FH_OUT/$(echo "$item" | tr ":+" "_-")  # task #806: the arm is part of the folder name
    [ ! -e $d/ops.complete ] || continue
    if [ "$(tries $d)" -ge 4 ]; then gave_up=1; continue; fi
    [ -n "$pick" ] || pick=$item
  done
  [ -n "$pick" ] || { echo "[t791] no item left (gave up on some: $gave_up)"; echo "T791_EXIT=$((gave_up * 6))"; exit $((gave_up * 6)); }
  left=$((FH_DEADLINE - $(date +%s)))
  if [ $ran -gt 0 ] && [ $left -lt 200 ]; then echo "[t791] $left s left: $pick goes to the next job"; echo "T791_EXIT=75"; exit 75; fi
  ran=$((ran + 1))
  IFS=: read -r MODE OP ROWS ARM <<< "$pick"
  case $MODE:$OP in ops:ff1|ops:to_qkv|ops:to_out|ops:ff2|ops:to_out_rp|ops:to_out_bf8|ops:to_out_cast8|ops:ff1_noact) ;;
    profile:ff1|profile:to_qkv|profile:to_out|profile:ff2|profile:to_out_rp|profile:to_out_bf8) ;;
    *) echo "[t791] bad item $pick"; exit 3;; esac
  OUT=$FH_OUT/$(echo "$pick" | tr ":+" "_-"); mkdir -p $OUT; echo $(($(tries $OUT) + 1)) > $OUT/tries; LOG=$OUT/run.log
  end=$((FH_DEADLINE - 70)); item_end=$(($(date +%s) + ${T791_ITEM_S:-180})); [ $item_end -ge $end ] || end=$item_end
  export T791_OP=$OP T791_ROWS=$ROWS T791_MODE=time T791_OUT=$OUT T791_END=$end
  unset T791_ARM TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_SUM TT_METAL_PROFILE_PERF_COUNTERS \
    TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY TT_METAL_PROFILER_DIR
  if [ $MODE = profile ]; then
    rm -rf $OUT/prof  # the profiler appends to an old csv
    export T791_MODE=profile T791_ARM=${ARM:-table} TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_SUM=1 \
      TT_METAL_PROFILE_PERF_COUNTERS=${T791_COUNTERS:-0} TT_METAL_PROFILER_MID_RUN_DUMP=1 \
      TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 TT_METAL_PROFILER_DIR=$OUT/prof
    T791_ARM=${T791_ARM//+/,}
  fi
  cd $OUT || exit 3
  echo "[t791] $pick host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s" | tee -a $LOG
  # pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
  timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 60)) "$DRV" -k test_t791_ops 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
  if [ $MODE = profile ] && [ -e ops.complete ]; then  # host only: the csv into the zone table, then pack the csv
    csv=$(ls prof/.logs/profile_log_device.csv prof/profile_log_device.csv 2>/dev/null | head -1)
    if [ -n "$csv" ] && python $FH_OUT/prof791.py "$csv" zones.json 2>&1 | tee -a $LOG; then gzip -1 -f "$csv"; else rm -f ops.complete; fi
  fi
  done=$([ -e ops.complete ] && echo yes || echo no)
  echo "[t791] $pick rc=$prc done=$done aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC" | tee -a $LOG
done
