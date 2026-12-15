#!/bin/bash
# K-E: ONE traced mesh smoke (the smoke_t cell of ke_ge4_window.sh v1, which stays unchanged) with tt-metal's trace-allocation tracker ON as a NON-fatal diagnostic (D-730 follow-up).
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ke_smoke 10 0 1 2 3 && bin/chips.sh run ke_smoke -- bash <this file> <outdir>; bin/chips.sh release ke_smoke
# mesh_drafter_sim --mode mesh4 --rounds 8 --k 7 --trace: B is captured in round 2, A in round 3, rounds 4-7 replay both.  The reference's results go to the host before the mesh drafter runs; the mesh drafter's traced stages
# return persistent tensors only.  PASS = hidden (rows[k]) PCC >= 0.999 + selector bit-equal in EVERY round, 0 trace errors; the log also says how many replays the tracker flagged and prints its first reports
# (op, allocation stack, python referrers).  ALL 4 CHIPS, ~3 min, SIGTERM only, op timeout 60 s.  Exit = the sim's.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests
P=/home/ttuser/ssinghal/qwen4_program
OUT=${1:?usage: ke_smoke_t_v2.sh <outdir>}; mkdir -p "$OUT"
[ -n "${TT_VISIBLE_DEVICES:-}" ] || { echo "ke_smoke_t_v2 STOP: TT_VISIBLE_DEVICES unset (run it under: bin/chips.sh run ke_smoke -- bash $0 <outdir>)"; exit 2; }
[ "$(echo "$TT_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)" = 4 ] || { echo "ke_smoke_t_v2 STOP: needs all 4 chips (TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES)"; exit 2; }
. $P/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KE_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} OMP_NUM_THREADS=1
export TT_METAL_TRACE_ALLOC_TRACKING=1 TT_METAL_TRACE_ALLOC_TRACEBACKS=1
echo "ke_smoke_t_v2: TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES load1=$(cut -d' ' -f1 /proc/loadavg) out=$OUT"
timeout -s TERM 900 taskset -c 0-3 "$PY" $T/mesh_drafter_sim.py --mode mesh4 --rounds 8 --k 7 --trace > "$OUT/smoke_t.log" 2>&1; rc=$?
grep -E "^round|^SUMMARY|^carry|trace_errors|trace_unsafe|FATAL|Error|Traceback" "$OUT/smoke_t.log" | cut -c1-420 | tail -n 24
echo "ke_smoke_t_v2 exit $rc (0 = PASS; the full log, with the tracker's reports (TRACE_UNSAFE_REPORT lines), is $OUT/smoke_t.log)"
exit $rc
