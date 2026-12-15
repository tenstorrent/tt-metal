#!/bin/bash
# K-E G-E3b chip window: the SILICON NUMERICS GATE of the v3 default config (FusedOpts: mm_tiles 32, norm_cores 16, head_bf8; G-E2b: traced 3.159 ms, D 3.315 ms) against the v0 base path, REAL weights + taps.
# ONE chip, ONE lone job, ~30 min, SIGTERM only, op timeout 60 s.  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ke_ge3b 45 0 && bin/chips.sh run ke_ge3b -- bash <this file> [label]; bin/chips.sh release ke_ge3b
# Steps (a failing carry / numref step stops the window; every step's full log is $OUT/<step>.log; the ge1 and ge3 verdicts are both reported, the exit code is the worse):
#   1 carry   tests/drafter_carry_sim.py on silicon with the v3 default: restored lane == warm lane, prefill-chunk ring == D5 ring, DraftPrefillHook fill == D5 (tiny tp-4 fixture)
#   2 numref  tests/numerics_ref_sim.py: Compare glue (v3 vs v0, per-layer residual PCC) on the tiny fixture, must pass on silicon before the long step
#   3 ge1     draft_ge1.py --fused v3 --ref v0: 16 users x 48 rounds teacher-forced on the CPU trajectories, both rank sets (v3, v0) fed the SAME rings / rows (4 ranks each, lockstep, one chip). Gates:
#               per-layer residual PCC (v3 vs v0, min over every round) >= 0.995 and final hidden PCC >= 0.998; proposals-equal vs the CPU trajectories >= 0.886 (the G-E1 floor with the bfp8 head; CPU measured 0.906);
#               |AL(device on the CPU trajectory) - AL(CPU records)| <= 0.05 (bf16 CPU path 3.531). Also reported: proposals-equal v3 vs v0 (the bf8 head moves some), per-layer PCC min / mean, max relative error.
#   4 ge3     draft_ge3.py (FusedOpts() = v3 now): arms P/A/B/C carry gates as before (B==P proposals 1.0, AL(B) within 2 % of AL(A), restore <= 100 us, trace on)
# Python-only on the merged build (the p0 tree env, as ke_ge3_window.sh); cores 0-3.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests
L=${1:-ke_ge3b_$(date -u +%m%d_%H%MZ)}
OUT=${KE_OUT:-/home/ttuser/ssinghal/qwen4_program/demo_runs/$L}; mkdir -p "$OUT"
[ -n "${TT_VISIBLE_DEVICES:-}" ] || { echo "K-E window STOP: TT_VISIBLE_DEVICES unset (run it under: bin/chips.sh run ke_ge3b -- bash $0)"; exit 2; }
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KE_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} OMP_NUM_THREADS=1
echo "K-E window ge3b $L: TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES TT_MESH_GRAPH_DESC_PATH=${TT_MESH_GRAPH_DESC_PATH:-} load1=$(cut -d' ' -f1 /proc/loadavg) out=$OUT"
step() {  # step <name> <timeout s> <grep> -- cmd...
  local n=$1 to=$2 g=$3; shift 4
  timeout -s TERM "$to" taskset -c 0-3 "$@" > "$OUT/$n.log" 2>&1; local rc=$?
  grep -E "$g|FATAL|Error|Traceback" "$OUT/$n.log" | cut -c1-400 | tail -n 14
  echo "step $n exit $rc"; return $rc
}
step carry 900 "carry round|ring[KV]|hook|SUMMARY" -- "$PY" $T/drafter_carry_sim.py || { echo "K-E window STOP: the carry checks failed on silicon (v3 default)"; exit 3; }
step numref 900 "round|SUMMARY" -- "$PY" $T/numerics_ref_sim.py --fused v3 --ref v0 || { echo "K-E window STOP: the Compare glue failed on silicon (v3 vs v0, tiny fixture)"; exit 4; }
step ge1 2400 "round 0:|round 47:|SUMMARY|NUMERICS|group .* rings" -- "$PY" $T/perf/draft/draft_ge1.py --label "$L" --fused v3 --ref v0 \
  --groups "0,1,2,3;4,5,6,7;8,9,10,11;12,13,14,15" --rounds 48
rc1=$?
/home/ttuser/ssinghal/qwen4_program/bin/receipt.sh /home/ttuser/ssinghal/wt/qwen4_dfl_ke "/home/ttuser/ssinghal/qwen4_program/g0/ke_ge1_${L}.json" "bash ke_ge3b_window.sh $L (ge1)" 2>/dev/null
step ge3 2100 "group .* arm|restore timing|SUMMARY" -- "$PY" $T/perf/draft/draft_ge3.py --label "$L"
rc3=$?
/home/ttuser/ssinghal/qwen4_program/bin/receipt.sh /home/ttuser/ssinghal/wt/qwen4_dfl_ke "/home/ttuser/ssinghal/qwen4_program/g0/ke_ge3_${L}.json" "bash ke_ge3b_window.sh $L (ge3)" 2>/dev/null
echo "K-E window ge3b $L: ge1 exit $rc1, ge3 exit $rc3"
exit $(( rc1 > rc3 ? rc1 : rc3 ))
