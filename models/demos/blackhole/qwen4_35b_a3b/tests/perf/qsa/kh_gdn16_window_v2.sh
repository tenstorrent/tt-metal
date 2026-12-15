#!/bin/bash
# K-H (D-761, v2) GDN step at B=16 W=2 with K-A's rows_full_bench.py (G-A0b proxy, variants stub / 1:0 / 3:0 / 3:3), ONE chip (claim kh-gdn16 on CHIP), ~15-25 min; NOT run by the builder.  v2 of kh_gdn16_window_v1.sh: B=16 runs the REAL 2-items-per-core round (QWEN4_GDN_CHUNK_ITEMS=2 + DEPTH_OUT=1 + DEPTH_IN_ITEMS=1; the guard hunk of K-A's d02de77eea1, so TREE = wt/qwen4_wide_acc, mock compile-only built B=16 R=2 for all 4 variants); the B=8 R=4 / B=4 R=8 controls run without it.  bench_gdn_step 32-lane bound dropped (overestimates ~15-25 us/layer).
# SINGLE-CHIP: parallel to other single-chip cells on distinct chips.  The bench is K-A's (TREE default wt/qwen4_dfl_ka); it already takes B = --rows and R = --reps with B * R <= 32.
#   CHIP=2 bash <h6>/models/demos/blackhole/qwen4_35b_a3b/tests/perf/qsa/kh_gdn16_window_v1.sh
# env: CHIP (default 2), TREE, BUILT, VARIANTS (default stub,1:0,3:0,3:3), LOAD_MAX=4.5, FORCE=1, OUT.  exit: 0 | 3 preflight / no claim | 4 CHIP_HOLD (D-755) | 5 load | 124 timeout | other = the bench's rc.  Do not edit while it runs (fixes: v2).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; CHIP=${CHIP:-2}; TASK=kh-gdn16; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_acc}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=$TREE/models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn; TENV=$P/b5/b5-model/p0/p0_tree_env_v1.sh
VARIANTS=${VARIANTS:-stub,1:0,3:0,3:3}; LOAD_MAX=${LOAD_MAX:-4.5}; STAMP=$(date -u +%m%d_%H%MZ); OUT=${OUT:-$P/kd/kh_gdn16/$STAMP}; mkdir -p "$OUT"; LOG=$OUT/window.log
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
[ -e "$P/CHIP_HOLD" ] && { say "HOLD: $P/CHIP_HOLD present (D-755): no chip work"; exit 4; }
[ -f "$T/rows_full_bench.py" ] && [ -f "$BUILT/ttnn/ttnn/_ttnn.so" ] && [ -f "$TENV" ] || { say "PREFLIGHT: $T/rows_full_bench.py / merged build / tree env missing"; exit 3; }
load1=$(cut -d' ' -f1 /proc/loadavg); if [ "${FORCE:-0}" != 1 ] && awk -v l="$load1" -v m="$LOAD_MAX" 'BEGIN{exit !(l>m)}'; then say "PREFLIGHT: load1 $load1 > $LOAD_MAX (FORCE=1)"; exit 5; fi
say "kh-gdn16: tree=$TREE ($(git -C $TREE rev-parse --short HEAD 2>/dev/null)) chip=$CHIP variants=$VARIANTS load1=$load1 out=$OUT"
$CH acquire $TASK 45 $CHIP | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
[ -e "$P/CHIP_HOLD" ] && { say "HOLD appeared after the claim: stop"; exit 4; }
RC=0
for cfg in "16 2" "8 4" "4 8"; do set -- $cfg; b=$1; r=$2; ci=1; [ "$b" = 16 ] && ci=2   # B=16 R=2 first (the question; CHUNK_ITEMS=2), then the controls (B * R = 32 each)
  timeout -s TERM 900 $CH run $TASK -- bash -c ". $TENV $TREE $BUILT && cd $TREE && TT_METAL_OPERATION_TIMEOUT_SECONDS=60 QWEN4_GDN_CHUNK_ITEMS=$ci QWEN4_GDN_DEPTH_OUT=1 QWEN4_GDN_DEPTH_IN_ITEMS=1 taskset -c 0-3 $PY $T/rows_full_bench.py --label kh16_b${b}r${r} --rows $b --reps $r --variants $VARIANTS --depth-out 1 --secs 10 --out $OUT/b${b}r${r}.json" > $OUT/b${b}r${r}.log 2>&1
  rc=$?; say "B=$b R=$r rc=$rc"; tail -n 6 $OUT/b${b}r${r}.log | cut -c1-240 | tee -a "$LOG"
  if [ $rc -ne 0 ]; then RC=$rc; [ "$b" = 16 ] && break; fi   # a failing B=16 stops (report, do not retry); a failing control is reported, the rest still run
done
exit $RC
