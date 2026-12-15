#!/bin/bash
# K-E G-E1 chip window (DFLASH2_PLAN.md W3): ONE chip, ONE lone job, SIGTERM only, ~30 min, op timeout 60 s. The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/watch_local.sh | tail -n1        # claims=[] foreign=0 (or only the chips this window takes)
#   bin/chips.sh acquire ke_ge1 40 2                                                # ONE chip (any free chip will do)
#   bin/chips.sh run ke_ge1 -- bash <this file> [label]                             # label default ke_ge1_<date>
#   bin/chips.sh release ke_ge1
# Order (a failing step stops the window): (1) walk op on silicon, 40 tables + 2 mutants (draft_walk_sim.py is device-agnostic); (2) tiny tp-4 lockstep vs the torch mirror (draft_sim_check.py
# --tp 4); (3) G-E1 with REAL weights and taps: 16 users (4 groups of 4, ~1137 anchors) teacher-forced on the CPU trajectory, gates: proposals equal at the bf16 floor (>= 0.886; 95 % is unreachable even in exact fp32: 0.916), AL within 0.05 of the CPU AL.
# Run from the worktree that holds the code (default wt/qwen4_dfl_ke) on the MERGED build env (bin/ke_env.sh: ke_tree_env); cores: the caller pins (taskset 0-3 for timing cells; this window takes no timing).
set -u
TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_dfl_ke}
. /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh
WT=$TREE; ke_tree_env
T=models/demos/blackhole/qwen4_35b_a3b/tests
L=${1:-ke_ge1_$(date -u +%m%d_%H%MZ)}
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60}
timeout -s TERM 600 "$PY" $T/draft_walk_sim.py 2>&1 | grep -E "SUMMARY|Error|FATAL" | cut -c1-300
[ "${PIPESTATUS[0]}" = 0 ] || { echo "K-E window STOP: draft_walk on silicon failed"; exit 3; }
timeout -s TERM 900 "$PY" $T/draft_sim_check.py --tp 4 --rounds 3 2>&1 | grep -E "round|SUMMARY|Error|FATAL" | cut -c1-300
[ "${PIPESTATUS[0]}" = 0 ] || { echo "K-E window STOP: tiny tp-4 lockstep failed"; exit 4; }
timeout -s TERM 2400 "$PY" $T/perf/draft/draft_ge1.py --label "$L" --groups "0,1,2,3;4,5,6,7;8,9,10,11;12,13,14,15" --rounds 1000 2>&1 | grep -E "round|SUMMARY|Error|FATAL" | cut -c1-300
exit "${PIPESTATUS[0]}"
