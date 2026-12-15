#!/bin/bash
# K-H (D-761) multi-row QSA scorer vs S1.v2, ONE chip (claim kh-rows on CHIP, own JIT cache via chips.sh run), ~10-20 min; NOT run by the builder: the coordinator slots it on a free chip.
# Cells: shapes b4w8 / b8w4 / b16w2 x ctx 8K / 32K / 128K (bench_score_rows_chip.py: numerics rows vs v2 + time per call, ratio rows/v2).  SINGLE-CHIP: runs in parallel with other single-chip cells on distinct chips.
#   CHIP=1 bash <h6>/models/demos/blackhole/qwen4_35b_a3b/tests/perf/qsa/kh_rows_window_v1.sh        (queue: queue_kh_rows_v1.sh <pids>)
# env: CHIP (default 1), TREE (default wt/qwen4_wide_h6), BUILT (merged build), SHAPES, CTX, ITERS, LOAD_MAX=4.5, FORCE=1, OUT.   Flags set here: QWEN4_PAGED_IDX_V2=1 (the S1.v2 kernels the rows scorer reuses).
# exit: 0 pass | 3 preflight / no claim (retryable) | 4 CHIP_HOLD present (D-755: nothing runs) | 5 load | 124 timeout | 1 numerics fail | other = the bench's rc.   Do not edit while it runs (fixes: kh_rows_window_v2.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; CHIP=${CHIP:-1}; TASK=kh-rows; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_h6}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=$TREE/models/demos/blackhole/qwen4_35b_a3b/tests/perf/qsa; TENV=$P/b5/b5-model/p0/p0_tree_env_v1.sh
SHAPES=${SHAPES:-b4w8,b8w4,b16w2}; CTX=${CTX:-8192,32768,131072}; ITERS=${ITERS:-50}; LOAD_MAX=${LOAD_MAX:-4.5}; STAMP=$(date -u +%m%d_%H%MZ); OUT=${OUT:-$P/kd/kh_rows/$STAMP}; mkdir -p "$OUT"; LOG=$OUT/window.log
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
[ -e "$P/CHIP_HOLD" ] && { say "HOLD: $P/CHIP_HOLD present (D-755): no chip work"; exit 4; }
[ -f "$T/bench_score_rows_chip.py" ] && [ -f "$BUILT/ttnn/ttnn/_ttnn.so" ] && [ -f "$TENV" ] || { say "PREFLIGHT: bench / merged build ($BUILT) / tree env missing"; exit 3; }
load1=$(cut -d' ' -f1 /proc/loadavg); if [ "${FORCE:-0}" != 1 ] && awk -v l="$load1" -v m="$LOAD_MAX" 'BEGIN{exit !(l>m)}'; then say "PREFLIGHT: load1 $load1 > $LOAD_MAX (FORCE=1)"; exit 5; fi
say "kh-rows: tree=$TREE ($(git -C $TREE rev-parse --short HEAD 2>/dev/null)) chip=$CHIP shapes=$SHAPES ctx=$CTX iters=$ITERS load1=$load1 out=$OUT"
$CH acquire $TASK 60 $CHIP | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
[ -e "$P/CHIP_HOLD" ] && { say "HOLD appeared after the claim: stop"; exit 4; }
timeout -s TERM 1500 $CH run $TASK -- bash -c ". $TENV $TREE $BUILT && cd $TREE && TT_METAL_OPERATION_TIMEOUT_SECONDS=120 QWEN4_PAGED_IDX_V2=1 taskset -c 0-3 $PY $T/bench_score_rows_chip.py --shapes $SHAPES --ctx $CTX --iters $ITERS --out $OUT/cells.jsonl" > $OUT/bench.log 2>&1
rc=$?; say "bench rc=$rc"; grep -h '^{' $OUT/bench.log | cut -c1-260 | tee -a "$LOG"; grep RESULT $OUT/bench.log | tee -a "$LOG"
exit $rc
