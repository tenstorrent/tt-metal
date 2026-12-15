#!/bin/bash
# G-A1 chip window (K-A, KA_DESIGN.md section 13.4): the SMALL real-numerics check of the REAL chunked gdn_step round on ONE chip, then its per-layer time.  NOT RUN by the builder.  ONE chip, ONE lone job, SIGTERM only, <= 25 min of
# device time (budget guard below), op timeout 60 s.  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/watch_local.sh | tail -n1      # claims=[] foreign=0 (or only the chips this window takes)
#   bin/chips.sh acquire ga1 30 2                                               # ONE chip (2 = card B; any free chip will do), 30 min claim
#   bin/chips.sh run ga1 -- bash models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/real_chunk_window.sh [label]      # from the worktree root; label default ga1_<date>
#   bin/chips.sh release ga1
# What each case checks (tests/perf/gdn/real_chunk_check.py): the state, the gated rows, the pending records and the stacked ring of the REAL kernel against the SERIAL chain (gdn_step.reference_step row by row), on the previous
# round's records advanced by a MIX of lanes (idle / partial / full), the trunk's carrier layout j B + u.  tf32 = the Neumann matmul solve (--solve 1, tf32 operands), fp32 = the SFPU triangle solve (--solve 2).  Gates: state PCC >= 0.9999,
# idle lanes bit-equal, gated PCC >= 0.999 (every row j >= 0.998), record k / u PCC >= 0.999, g to 2e-3, the ring exact (history roles untouched, W roles = the rows' conv inputs), everything finite.  ttsim PASSED b4w8 (Neumann and SFPU
# solve), b4w8 full / one / idle advances, b8w4, b4w5, b4w2 and the adaptive widths (real_chunk_sim.sh) before this window; the chip adds the real tf32 / fp32 rounding, the NoC ordering and the timing.
# PART A  correctness (each case ~1 min incl. the JIT): B=4 W=8 tf32 + fp32 (default mix), all-full / all-one / all-idle advances (tf32), B=8 W=4 tf32 + fp32, B=4 W=5, the adaptive widths (previous round 8 rows -> this 4; 2 -> 8).
#   A FAIL stops the window (no timing from a kernel that is not known to be correct).
# PART B  per-layer time (trace replay, 8 launches per trace, median of 30 windows): B=4 W=8 / 5 / 4 and B=8 W=4, tf32 and fp32.  Read against the census stub (83.8 us per layer, B = 4 W = 8: the G-A0c record) -- "keep c" = the real
#   round must not give that census back: PASS t(B4 W8 tf32) <= 100 us, STOP > 150 (the G-A0c pre-registration), AMBER between; the reader gathers ~360 small NoC reads per item and the u scaling by gamma adds ~1.5 us, the removed conv-shift
#   matmuls save ~6 us (estimates, unmeasured): the per-row slope vs the base 1-row layer is read from W = 4 / 5 / 8.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
L=${1:-ga1_$(date -u +%m%d_%H%MZ)}
BUDGET=${BUDGET_S:-1500}; T0=$(date +%s)
export PYTHONPATH=$PWD TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} QWEN4_GDN_OUTLINE=1
left() { echo $((BUDGET - ($(date +%s) - T0))); }
rc=0
# step NAME NOMINAL_S MIN_LEFT_S cmd...  -> prints the check / time / verdict lines; STEP_RC; SKIPS (99) when MIN_LEFT_S is not left
step() {
  local name=$1 nom=$2 need=$3; shift 3
  local l; l=$(left)
  if [ "$l" -lt "$need" ]; then echo "SKIP $name: ${l}s left of the ${BUDGET}s budget, needs ${need}s"; STEP_RC=99; return 0; fi
  local t=$((l - 60 < nom ? l - 60 : nom))
  echo "STEP $name (limit ${t}s, ${l}s left)"
  timeout -s TERM "$t" "$@" 2>&1 | grep --line-buffered -E '"ev": "(check|time)"|REAL_CHUNK|Traceback|Error' | cut -c1-900
  STEP_RC=${PIPESTATUS[0]}
  echo "END $name rc=$STEP_RC ($(left)s left)"
}
case_() {  # tag nominal_s args...   -> a correctness case; a FAIL stops the window
  local tag=$1 nom=$2; shift 2
  step "check_$tag" "$nom" 150 "$PY" $T/real_chunk_check.py --label ${L}_$tag "$@"
  [ "$STEP_RC" = 0 ] || { echo "WINDOW STOP: case $tag failed or was skipped (rc=$STEP_RC): no timing from a kernel that is not known to be correct"; exit 3; }
}
echo "== PART A: correctness, $(date -u +%H:%MZ)"
case_ b4w8_tf32 240 --rows 4 --width 8 --solve 1
case_ b4w8_fp32 240 --rows 4 --width 8 --solve 2
case_ b4w8_full 150 --rows 4 --width 8 --solve 1 --adv 8,8,8,8 --seed 6
case_ b4w8_one 150 --rows 4 --width 8 --solve 1 --adv 1,1,1,1 --seed 7
case_ b4w8_idle 150 --rows 4 --width 8 --solve 1 --adv 0,0,0,0 --seed 8
case_ b8w4_tf32 200 --rows 8 --width 4 --solve 1
case_ b8w4_fp32 200 --rows 8 --width 4 --solve 2
case_ b4w5_tf32 150 --rows 4 --width 5 --solve 1
case_ b4w4_prev8 150 --rows 4 --width 4 --prev-width 8 --seed 9
case_ b4w8_prev2 150 --rows 4 --width 8 --prev-width 2 --seed 10

echo "== PART B: per-layer time (trace replay), $(date -u +%H:%MZ)"
for spec in "b4w8_tf32:--rows 4 --width 8 --solve 1" "b4w8_fp32:--rows 4 --width 8 --solve 2" "b4w5_tf32:--rows 4 --width 5 --solve 1" "b4w4_tf32:--rows 4 --width 4 --solve 1" "b8w4_tf32:--rows 8 --width 4 --solve 1" "b8w4_fp32:--rows 8 --width 4 --solve 2"; do
  tag=${spec%%:*}; args=${spec#*:}
  step "time_$tag" 150 120 "$PY" $T/real_chunk_check.py --label ${L}_t_$tag $args --time 30
  [ "$STEP_RC" = 0 ] || rc=1
done
echo "REAL_CHUNK WINDOW DONE rc=$rc label=$L ($(left)s left)"
exit $rc
