#!/bin/bash
# V2 of rows_full_ga0bc_window.sh (which died at its first smoke: smoke() indexed 7 positional arguments, its calls pass 6). Same steps, same budget guard.
# G-A0b + G-A0c chip window (DFLASH2_PLAN.md K-A gates): ONE chip, ONE lone job, SIGTERM only, <= 40 min of device time (budget guard below), op timeout 60 s.  READY, NOT LAUNCHED (W-B0 holds the chips until ~13:00Z).
# The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/watch_local.sh | tail -n1      # claims=[] foreign=0 (or only the chips this window takes)
#   bin/chips.sh acquire ga0bc 45 2                                             # ONE chip (2 = card B; any free chip will do), 45 min claim
#   bin/chips.sh run ga0bc -- bash <this file> [label]                          # label default ga0bc_<date>
#   bin/chips.sh release ga0bc
# Needs the tree state the host gates passed: tests/perf/gdn/rows_full_sim_matrix.sh (G-A0b ttsim), rows_full_chunk_sim.sh (G-A0c ttsim), rows_full_offpath.sh (ELF proof), both test files.  Time budget BUDGET_S (default 2400): every step runs under
# `timeout` = min(its nominal limit, what is left - 60 s) and a step whose minimum is not left is SKIPPED (printed), so the window ends within 40 min whatever the JIT / trace times do; typical total ~25 min.
# PART A  G-A0b, the sequential proxy (the OLD instrument, now the control):  smoke B=4 R=8 modes 1,3,3:3,7:7 and B=8 R=4 modes 1,3 (a FAIL stops the window: no timing from a broken proxy), then the bench: B=4 R=4,8 and B=8 R=4,
#   variants stub (G-A0 recurrence only), 1:0 (per-row work), 3:0 (+ V2 records), 3:3 (+ V2 replay of 3 rows).  OLD rule (informational now): PASS t_8 <= 200 us and slope <= 17; STOP t_8 > 300 or slope > 25.5; read extras_us_per_row.
# PART B  G-A0c, the chunked / WY census stub (QWEN4_GDN_ROWS_CHUNKED_STUB, needs QWEN4_GDN_OUTLINE=1 for the TRISC text to fit): smoke (the stub is a real chunk: state, rows and records are checked against the serial chain) B=4 R=8 modes
#   0:0:1,0:0:2, B=4 R=5 and B=8 R=4 mode 0:0:1; then the bench B=4 R=4,5,8 and B=8 R=4, variants stub, 3:1 (sequential with record + replay: the control at the same OUTLINE=1), chunk (Neumann solve), chunk2 (SFPU triangle_solve_tile).
#   PRE-REGISTERED (coordinator): PASS t_8 <= 100 us per layer (B = 4); STOP t_8 > 150 us; AMBER in between.  The slope band is read from t_4 / t_5 / t_8 (the `ga0c` record: fit slope + intercept vs the model 84.7 / 85.8 / 87.6 us, band +-11.9 us);
#   D-716 line for the real kernel's G-A1 (informational here): slope vs base <= 6 us/row/layer, stop > 13.  chunk2 prices `triangle_solve_tile` (X us per call, unmeasured): chunk2 - chunk = 4 X - the Neumann products it replaces (~1.7 us).
# PART C  (only if >= 420 s are left) V1 snapshot bench (5:0, DEPTH_OUT=2) for the V1-vs-V2 record; V2 is primary regardless (D-718).
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
L=${1:-ga0bc_$(date -u +%m%d_%H%MZ)}
BUDGET=${BUDGET_S:-2400}; T0=$(date +%s)
export PYTHONPATH=$PWD TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60}
left() { echo $((BUDGET - ($(date +%s) - T0))); }
rc=0
# step NAME NOMINAL_S MIN_LEFT_S FILTER cmd...   -> prints the lines of the command's output matching FILTER; sets STEP_RC; SKIPS (STEP_RC=99) when MIN_LEFT_S is not left
step() {
  local name=$1 nom=$2 need=$3 filt=$4; shift 4
  local l; l=$(left)
  if [ "$l" -lt "$need" ]; then echo "SKIP $name: ${l}s left of the ${BUDGET}s budget, needs ${need}s"; STEP_RC=99; return 0; fi
  local t=$((l - 60 < nom ? l - 60 : nom))
  echo "STEP $name (limit ${t}s, ${l}s left)"
  timeout -s TERM "$t" "$@" 2>&1 | grep --line-buffered -E "$filt" | cut -c1-900
  STEP_RC=${PIPESTATUS[0]}
  echo "END $name rc=$STEP_RC ($(left)s left)"
}
smoke() {  # name rows reps modes depth_out nominal_s   (v1 read $6 / $7 of these 6 arguments: "$7: unbound variable" under set -u)
  [ $# -eq 6 ] || { echo "window v2: smoke needs 6 arguments, got $#: $*"; exit 64; }
  step "smoke_$1" "$6" 200 'ROWS_FULL|Traceback|Error' env QWEN4_GDN_DEPTH_OUT=$5 "$PY" $T/rows_full_smoke.py --label ${L}_smoke_$1 --rows $2 --reps $3 --modes $4
  [ "$STEP_RC" = 0 ] || { echo "WINDOW STOP: smoke $1 failed or was skipped (rc=$STEP_RC): no timing from a stub that is not known to be correct"; exit 3; }
}
BENCH='^\{"ev": "(ga0b|ga0c|closed)"'

echo "== PART A: G-A0b (sequential proxy), $(date -u +%H:%MZ)"
smoke a_b4r8 4 8 1,3,3:3,7:7 1 300
smoke a_b8r4 8 4 1,3 1 240
step bench_a 780 420 "$BENCH" "$PY" $T/rows_full_bench.py --label ${L}_bench_a --rows 4,8 --reps 4,8 --variants stub,1:0,3:0,3:3 --depth-out 1 --secs 10
[ "$STEP_RC" = 0 ] || rc=1

echo "== PART B: G-A0c (chunked / WY census stub), QWEN4_GDN_OUTLINE=1, $(date -u +%H:%MZ)"
export QWEN4_GDN_OUTLINE=1
smoke b_b4r8 4 8 0:0:1,0:0:2 1 300
smoke b_b4r5 4 5 0:0:1 1 200
smoke b_b8r4 8 4 0:0:1 1 200
step bench_b 900 420 "$BENCH" "$PY" $T/rows_full_bench.py --label ${L}_bench_b --rows 4,8 --reps 4,5,8 --variants stub,3:1,chunk,chunk2 --depth-out 1 --secs 10
[ "$STEP_RC" = 0 ] || rc=1
unset QWEN4_GDN_OUTLINE

echo "== PART C: V1 snapshot bench (optional), $(date -u +%H:%MZ)"
step bench_c 360 420 "$BENCH" "$PY" $T/rows_full_bench.py --label ${L}_bench_c --rows 4 --reps 4,8 --variants 5:0 --depth-out 2 --secs 10
[ "$STEP_RC" = 0 ] || [ "$STEP_RC" = 99 ] || rc=1
echo "WINDOW DONE rc=$rc elapsed $(($(date +%s) - T0))s"
exit $rc
