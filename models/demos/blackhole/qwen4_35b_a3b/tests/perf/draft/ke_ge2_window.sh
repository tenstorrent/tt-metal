#!/bin/bash
# K-E G-E2 chip window (phase 2): D = the fused Dflash2 draft round at B = 4 in situ.  ALL FOUR chips, ~25 min of the 45-min claim, SIGTERM only, op timeout 60 s.  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ke_ge2 45 0 1 2 3 && bin/chips.sh run ke_ge2 -- bash <this file> [label]; bin/chips.sh release ke_ge2
# Steps (a failing step stops the window; every step's full log is $OUT/<step>.log):
#   1 ranks  draft_ge2.py x4 CONCURRENTLY, one process per chip (TT_VISIBLE_DEVICES=<c> + the p150 1x1 descriptor, own JIT cache, core c of 0-3): the tp rank of chip c with its REAL shard, eager segments
#            (D5 / D6 / selector) and the TRACED round (+ with the per-round table restage).  A trace-capture failure is reported (trace_error), the eager numbers stand.
#   2 ar     draft_ar.py on the 1x4 ring: ONE process, the claim's 4 chips, 10 back-to-back all_reduce [32, 2048] bf16 (Ring and Linear) = the round's collectives.
#   3 report D = max over ranks of the traced round + 10 x AR (serialised: no compute / collective overlap credited), vs the G-E2 gate D <= 4.0 ms (the stock-op round was 6.93 ms [E]); one line + g0/ke_ge2_<label>.json.
# Python-only on the merged build (the p0 tree env, as ke_ge1_window_v2.sh).  Timing cells run on cores 0-3 (CPU rules).
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/draft
L=${1:-ke_ge2_$(date -u +%m%d_%H%MZ)}
G0=/home/ttuser/ssinghal/qwen4_program/g0
OUT=${KE_OUT:-/home/ttuser/ssinghal/qwen4_program/demo_runs/$L}; mkdir -p "$OUT"
[ -n "${TT_VISIBLE_DEVICES:-}" ] || { echo "K-E window STOP: TT_VISIBLE_DEVICES unset (run it under: bin/chips.sh run ke_ge2 -- bash $0)"; exit 2; }
[ "$TT_VISIBLE_DEVICES" = "0,1,2,3" ] || { echo "K-E window STOP: the G-E2 window needs the claim of chips 0,1,2,3 (got $TT_VISIBLE_DEVICES)"; exit 2; }
CLAIM=$TT_VISIBLE_DEVICES; CACHE=${TT_METAL_CACHE:-/home/ttuser/ssinghal/qwen4_program/cache/ke_ge2}
MGD1=/home/ttuser/ssinghal/main/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KE_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} OMP_NUM_THREADS=1
echo "K-E window ge2 $L: claim=$CLAIM load1=$(cut -d' ' -f1 /proc/loadavg) out=$OUT"
# 1: the four ranks, concurrently
pids=""
for c in 0 1 2 3; do
  ( TT_VISIBLE_DEVICES=$c TT_MESH_GRAPH_DESC_PATH=$MGD1 TT_METAL_CACHE=$CACHE/r$c timeout -s TERM 1500 taskset -c $c "$PY" $T/draft_ge2.py --label "$L" --rank $c > "$OUT/ranks_r$c.log" 2>&1; echo $? > "$OUT/ranks_r$c.rc" ) &
  pids="$pids $!"
done
wait $pids
bad=0
for c in 0 1 2 3; do
  grep -E "SUMMARY|FATAL|Error|Traceback|TRACE FAILED" "$OUT/ranks_r$c.log" | cut -c1-300 | tail -n 4
  [ "$(cat "$OUT/ranks_r$c.rc" 2>/dev/null)" = 0 ] || { echo "rank $c FAILED (rc $(cat "$OUT/ranks_r$c.rc" 2>/dev/null))"; bad=1; }
done
[ $bad = 0 ] || { echo "K-E window STOP: a rank failed"; exit 3; }
# 2: the collectives on the 1x4 ring (the claim's own chips, no p150 descriptor)
TT_VISIBLE_DEVICES=$CLAIM TT_METAL_CACHE=$CACHE/ar timeout -s TERM 600 taskset -c 0-3 "$PY" $T/draft_ar.py --out "$G0/ke_ge2_${L}_ar.json" > "$OUT/ar.log" 2>&1
echo "step ar exit $?"; grep -E "SUMMARY|FATAL|Error|Traceback" "$OUT/ar.log" | cut -c1-300 | tail -n 4
# 3: D
"$PY" - "$L" "$G0" <<'PYEOF'
import json, sys
L, G0 = sys.argv[1], sys.argv[2]
rk = [json.load(open(f"{G0}/ke_ge2_{L}_r{c}.json")) for c in range(4)]
try:
    ar = json.load(open(f"{G0}/ke_ge2_{L}_ar.json"))["cases"]
except Exception:
    ar = []
tr = [r["traced_ms"]["median"] for r in rk if r["traced_ms"]]
trs = [r["traced_restage_ms"]["median"] for r in rk if r["traced_restage_ms"]]
eg = [r["eager_ms"]["total"] for r in rk]
arr = {c["topology"]: c["round_ms_median"] for c in ar if "round_ms_median" in c}
best_ar = min(arr.values()) if arr else None
out = dict(label=L, rank_traced_ms=tr, rank_traced_restage_ms=trs, rank_eager_ms=eg, trace_errors=[r["trace_error"] for r in rk], ar_round_ms=arr)
if len(tr) == 4 and best_ar is not None:
    out["D_ms"] = round(max(tr) + best_ar, 3)
    out["D_restage_ms"] = round(max(trs) + best_ar, 3) if len(trs) == 4 else None
    out["gate_ok"] = out["D_ms"] <= 4.0
json.dump(out, open(f"{G0}/ke_ge2_{L}.json", "w"))
print(f"SUMMARY ke_ge2 {L}: D_rank traced max {max(tr) if tr else None} ms (+restage {max(trs) if trs else None}) + 10 AR {arr} = D {out.get('D_ms')} ms (gate <= 4.0; stock 6.93) "
      f"eager ranks {eg} trace_errors {out['trace_errors']} {'PASS' if out.get('gate_ok') else 'FAIL/INCOMPLETE'}")
sys.exit(0 if out.get("gate_ok") else 1)
PYEOF
rc=$?
/home/ttuser/ssinghal/qwen4_program/bin/receipt.sh /home/ttuser/ssinghal/wt/qwen4_dfl_ke "$G0/ke_ge2_${L}.json" "bash ke_ge2_window.sh $L" 2>/dev/null
exit $rc
