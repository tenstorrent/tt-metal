#!/bin/bash
# K-E G-E4 chip window: the MESH DRAFTER alone on the real 1 x 4 ring (K-E phase 3: draft rank r on chip r of the SAME mesh the verify model runs on, ttnn.all_reduce on the ring for the 10 block partials + the 2 codebook partials, per-chip
# top-16 + one small host merge, two traces per round), REAL weights, REAL taps (the five K-G slot tensors, written in place every round), B = 4.  ALL 4 CHIPS, ONE lone job, ~45 min, SIGTERM only, op timeout 60 s.
# The caller holds the claim (nothing else may touch the chips; TI / K-H windows first):
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ke_ge4 60 0 1 2 3 && bin/chips.sh run ke_ge4 -- bash <this file> [label]; bin/chips.sh release ke_ge4
# Cells (a failing smoke stops the window; every cell's full log is $OUT/<cell>.log; the exit code is the worst of the numerics / D verdicts):
#   1 smoke   tests/mesh_drafter_sim.py --mode mesh4          tiny tp-4 fixture on the REAL ring: one SPMD rank object (PerDevice shards, replicated tables, generic_op custom ops, ttnn.all_reduce, per-chip top-16 + host merge)
#                                                              vs the lockstep reference ranks replicated on every chip: hidden PCC >= 0.999, proposals equal >= 0.9.  ~3 min.  A failure here = SPMD / CCL wiring: STOP (3).
#   2 smoke_t same with --trace (informational: the stage capture on the mesh; a failure turns the traced cell off, the eager cell still runs)
#   3 eager   draft_ge4.py (no trace): 8 users x 48 rounds teacher-forced on the CPU trajectories (real taps / rings), then 50 bench rounds.  Gates: proposals equal vs the CPU records >= 0.886,
#             |AL(device on the CPU trajectory) - AL(CPU)| <= 0.05.  The D target is NOT applied (eager D is informational). Reports the eager D and the host split (enqueue A / read + merge + stage / enqueue B).
#   4 traced  draft_ge4.py --trace (A = append .. top-16, B = codebook rows .. walk, 2 eager warm rounds then capture): the SAME numerics gates, and D (step + read, median of the bench rounds) <= 3.5 ms (the budget; G-E2b one rank, no
#             CCL: 3.32 ms).  rc 3 = numerics fine, D missed.  The JSON has the host split and the per-stage trace errors (a failed capture falls back to eager and says so).
# Python-only on the merged build (the p0 tree env); timing on cores 0-3 (CPU rules).
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests
P=/home/ttuser/ssinghal/qwen4_program
L=${1:-ke_ge4_$(date -u +%m%d_%H%MZ)}
OUT=${KE_OUT:-$P/demo_runs/$L}; mkdir -p "$OUT"
[ -n "${TT_VISIBLE_DEVICES:-}" ] || { echo "K-E window STOP: TT_VISIBLE_DEVICES unset (run it under: bin/chips.sh run ke_ge4 -- bash $0)"; exit 2; }
[ "$(echo "$TT_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)" = 4 ] || { echo "K-E window STOP: the mesh drafter needs all 4 chips (TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES)"; exit 2; }
. $P/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KE_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} OMP_NUM_THREADS=1
GROUPS_=${GROUPS_:-"0,1,2,3;4,5,6,7"}; ROUNDS=${ROUNDS:-48}; TRACE_MB=${TRACE_MB:-256}
echo "K-E window ge4 $L: TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES groups='$GROUPS_' rounds=$ROUNDS trace_mb=$TRACE_MB load1=$(cut -d' ' -f1 /proc/loadavg) out=$OUT"
step() {  # step <name> <timeout s> <grep> -- cmd...
  local n=$1 to=$2 g=$3; shift 4
  timeout -s TERM "$to" taskset -c 0-3 "$@" > "$OUT/$n.log" 2>&1; local rc=$?
  grep -E "$g|FATAL|Error|Traceback|TRACE" "$OUT/$n.log" | cut -c1-500 | tail -n 14
  echo "step $n exit $rc"; return $rc
}
step smoke 900 "round|SUMMARY" -- "$PY" $T/mesh_drafter_sim.py --mode mesh4 --rounds 4 || { echo "K-E window STOP: the mesh drafter smoke failed on the real ring (SPMD / CCL wiring)"; exit 3; }
TR=1
step smoke_t 900 "round|SUMMARY" -- "$PY" $T/mesh_drafter_sim.py --mode mesh4 --rounds 8 --k 7 --trace || { echo "smoke_t failed: the traced cell is skipped"; TR=0; }
step eager 2400 "group .* round|SUMMARY" -- "$PY" $T/perf/draft/draft_ge4.py --label "${L}_eager" --groups "$GROUPS_" --rounds "$ROUNDS" --bench 50 --d-target 1e9 --l1-small 4096
rc1=$?
$P/bin/receipt.sh /home/ttuser/ssinghal/wt/qwen4_dfl_ke "$P/g0/ke_ge4_${L}_eager.json" "bash ke_ge4_window.sh $L (eager)" 2>/dev/null
rc2=0
if [ $TR = 1 ]; then
  step traced 2400 "group .* round|SUMMARY" -- "$PY" $T/perf/draft/draft_ge4.py --label "${L}_traced" --groups "$GROUPS_" --rounds "$ROUNDS" --bench 100 --trace --trace-mb "$TRACE_MB" --l1-small 4096
  rc2=$?
  $P/bin/receipt.sh /home/ttuser/ssinghal/wt/qwen4_dfl_ke "$P/g0/ke_ge4_${L}_traced.json" "bash ke_ge4_window.sh $L (traced)" 2>/dev/null
fi
echo "K-E window ge4 $L: eager exit $rc1 (0 pass, 3 D missed, 1 numerics), traced exit $rc2 (skipped: $((1 - TR)))"
exit $(( rc1 > rc2 ? rc1 : rc2 ))
