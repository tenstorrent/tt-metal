#!/bin/bash
# K-E G-E3 chip window (phase 2): the draft ring as a prefix-cache record member.  ONE chip, ~35 min, SIGTERM only, op timeout 60 s.  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ke_ge3 45 0 && bin/chips.sh run ke_ge3 -- bash <this file> [label]; bin/chips.sh release ke_ge3
# Steps (a failing step stops the window; every step's full log is $OUT/<step>.log):
#   1 carry  tests/drafter_carry_sim.py on silicon: restored lane == warm lane (bit equal), prefill-chunk ring == D5-appended ring, the DraftPrefillHook fill == D5 (tiny tp-4 fixture; the sim's own checks, the chip must agree)
#   2 ge3    draft_ge3.py: REAL weights + taps, 16 users x 48 rounds, arms P (prefill ring) / A (mirror-warm, G-E1) / B (stale ring + RESTORED record) / C (cold): gates B==P proposals 1.0, AL(B) within 2 % of AL(A),
#            restore <= 100 us per ring-lane-copy program (traced), B proposals-equal >= the G-E1 floor; reports the cold-miss AL loss (K-I: 11.5 % pooled)
# Python-only on the merged build (the p0 tree env, as ke_ge1_window_v2.sh); cores 0-3.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests
L=${1:-ke_ge3_$(date -u +%m%d_%H%MZ)}
OUT=${KE_OUT:-/home/ttuser/ssinghal/qwen4_program/demo_runs/$L}; mkdir -p "$OUT"
[ -n "${TT_VISIBLE_DEVICES:-}" ] || { echo "K-E window STOP: TT_VISIBLE_DEVICES unset (run it under: bin/chips.sh run ke_ge3 -- bash $0)"; exit 2; }
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KE_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} OMP_NUM_THREADS=1
echo "K-E window ge3 $L: TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES TT_MESH_GRAPH_DESC_PATH=${TT_MESH_GRAPH_DESC_PATH:-} load1=$(cut -d' ' -f1 /proc/loadavg) out=$OUT"
step() {  # step <name> <timeout s> <grep> -- cmd...
  local n=$1 to=$2 g=$3; shift 4
  timeout -s TERM "$to" taskset -c 0-3 "$@" > "$OUT/$n.log" 2>&1; local rc=$?
  grep -E "$g|FATAL|Error|Traceback" "$OUT/$n.log" | cut -c1-300 | tail -n 14
  echo "step $n exit $rc"; return $rc
}
step carry 900 "carry round|ring[KV]|hook|SUMMARY" -- "$PY" $T/drafter_carry_sim.py || { echo "K-E window STOP: the carry checks failed on silicon"; exit 3; }
step ge3 2100 "group .* arm|restore timing|SUMMARY" -- "$PY" $T/perf/draft/draft_ge3.py --label "$L"
rc=$?
/home/ttuser/ssinghal/qwen4_program/bin/receipt.sh /home/ttuser/ssinghal/wt/qwen4_dfl_ke "/home/ttuser/ssinghal/qwen4_program/g0/ke_ge3_${L}.json" "bash ke_ge3_window.sh $L" 2>/dev/null
exit $rc
