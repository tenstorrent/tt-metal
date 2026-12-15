#!/bin/bash
# K-E G-E1 chip window v2 (D-710 fix of ke_ge1_window.sh: v1 sourced bin/ke_env.sh, whose host-test `unset TT_VISIBLE_DEVICES` removed the claim's device mask while TT_MESH_GRAPH_DESC_PATH=p150
# stayed set -> "TT_FATAL: Physical chip id 0 not found in control plane chip mapping" in 6 s on chips 2 and 0; the scripts also open a 1 x 1 mesh now like the other benches: ttnn/draft/dev.py).
# ONE chip, ONE lone job, SIGTERM only, ~30 min, op timeout 60 s.  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ke_ge1 40 0 && bin/chips.sh run ke_ge1 -- bash <this file> [label]; bin/chips.sh release ke_ge1
# Steps (a failing step stops the window; every step's full log is $OUT/<step>.log, filtered lines are echoed):
#   1 walk    draft_walk_sim.py   the single-core walk op on silicon: 40 tables + 2 audit mutants vs eval_al.Draft.walk's model
#   2 tp4     draft_sim_check.py --tp 4 --bench-path   tiny fixture, 4 ranks in lockstep on this chip vs the torch mirror (shared device embed + bulk ring load)
#   3 ge1     draft_ge1.py        REAL weights + REAL taps, 16 users x every round (1137 anchors) teacher-forced on the CPU trajectories; gates: proposals equal >= 0.886 (floor), AL within 0.05
# Python-only on the merged build (the p0 tree env, as gc1_window.sh); cores 0-3 (no timing taken).
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests
L=${1:-ke_ge1_$(date -u +%m%d_%H%MZ)}
OUT=${KE_OUT:-/home/ttuser/ssinghal/qwen4_program/demo_runs/$L}; mkdir -p "$OUT"
[ -n "${TT_VISIBLE_DEVICES:-}" ] || { echo "K-E window STOP: TT_VISIBLE_DEVICES unset (run it under: bin/chips.sh run ke_ge1 -- bash $0)"; exit 2; }
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KE_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} OMP_NUM_THREADS=1
echo "K-E window v2 $L: TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES TT_MESH_GRAPH_DESC_PATH=${TT_MESH_GRAPH_DESC_PATH:-} load1=$(cut -d' ' -f1 /proc/loadavg) out=$OUT"
step() {  # step <name> <timeout s> <grep> -- cmd...
  local n=$1 to=$2 g=$3; shift 4
  timeout -s TERM "$to" taskset -c 0-3 "$@" > "$OUT/$n.log" 2>&1; local rc=$?
  grep -E "$g|FATAL|Error|Traceback" "$OUT/$n.log" | cut -c1-300 | tail -n 14
  echo "step $n exit $rc"; return $rc
}
step walk 600 "SUMMARY" -- "$PY" $T/draft_walk_sim.py || { echo "K-E window STOP: draft_walk on silicon failed"; exit 3; }
step tp4 900 "round|SUMMARY" -- "$PY" $T/draft_sim_check.py --tp 4 --rounds 3 --bench-path || { echo "K-E window STOP: tiny tp-4 lockstep failed"; exit 4; }
step ge1 2400 "round 0:|round 95:|SUMMARY|group" -- "$PY" $T/perf/draft/draft_ge1.py --label "$L" --groups "0,1,2,3;4,5,6,7;8,9,10,11;12,13,14,15" --rounds 1000
exit $?
