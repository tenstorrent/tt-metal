#!/bin/bash
# b2-gdn QWEN4_GDN_DEPTH_IN_ITEMS chip ladder (UNRUN until a chip slot; sim rungs: sim/run_depth_sim.sh + run_depth_mutants.sh): ONE chip, ONE lone job, SIGTERM only, op timeout 30 s.
#   chips.sh acquire b2-gdn <ttl> <chip>;  chips.sh run b2-gdn -- bash <this> smoke|bench [B]
# smoke  snapout_smoke.py rows 1 / 4 / 8 / 16 (p3) with QWEN4_GDN_DEPTH_IN_ITEMS=1, 2 chained steps, each COMPARED with the STOCK sim digests (sim/snapout/digests_r*_p3.json)
# bench  wp1_bench.py --only R0,RN,RD,RN2,RD2 at B (default 4): replay-only in-situ A/B (default depth 3 vs depth = items), alternating windows, profiler off.  Expected delta 0 us (host-only: no
#        kernel change, one item per core at B <= 8 so depth 3 buys nothing); the gain is L1 headroom (131,072 B per core at B <= 8, 65,536 B at B = 16)
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn; OUT=${OUT:-$D/logs/depth}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-30}
# D-98: WATCH=1 runs the SMOKE under the watcher (interval 1 s, count the dumps; on a hang retry once with TT_METAL_WATCHER_DISABLE_CB_SANITIZE=1); timing never runs with the watcher.
[ "${WATCH:-0}" = 1 ] && export TT_METAL_WATCHER=1
wdumps() { local f; f=$(ls -t "${TT_METAL_HOME:-.}"/generated/watcher/watcher.log 2>/dev/null | head -1); echo "watcher dumps: $([ -n "$f" ] && grep -c 'Dump #' "$f" || echo 'log not found')"; }
case ${1:-smoke} in
  smoke) rc=0
    for rows in 1 4 8 16; do
      echo "== snapout_smoke rows=$rows QWEN4_GDN_DEPTH_IN_ITEMS=1"
      QWEN4_GDN_P3=1 QWEN4_GDN_DEPTH_IN_ITEMS=1 timeout -s TERM 300 "$PY" $T/snapout_smoke.py --label chip_depth_r$rows --rows $rows --steps 2 --digests $D/sim/snapout/digests_r${rows}_p3.json 2>&1 | tee "$OUT/smoke_r$rows.log" | grep -E '^\{"ev": "step"|SNAPOUT|Error|error'
      [ "${PIPESTATUS[0]}" = 0 ] || rc=1
    done; [ "${WATCH:-0}" = 1 ] && wdumps; exit $rc;;
  bench) B=${2:-4}
    env -u TT_METAL_WATCHER QWEN4_GDN_PRESET=p3 QWEN4_GDN_DEPTH_OUT=2 timeout -s TERM 600 "$PY" $T/wp1_bench.py --label depth_bench_b$B --rows $B --only R0,RN,RD,RN2,RD2 --secs 6 2>&1 | tee "$OUT/bench_b$B.log" | grep -E '"unit"|wp1_summary|Error|error'
    "$PY" - "$OUT/bench_b$B.log" "$B" <<'PYEOF' | tee "$OUT/depth_delta_b$B.json"
import json, sys
log, B = sys.argv[1], int(sys.argv[2])
s = [json.loads(l) for l in open(log) if l.startswith('{"ev": "wp1_summary"')][-1]
d = [v for k, v in s.items() if k.startswith("depth_saved_us_")]
print(json.dumps(dict(ev="depth_delta", B=B, tag="replay-only", saved_us_per_layer=round(sum(d) / len(d), 2), windows=d, expected_us=0.0, note="host-only change; gain = L1 headroom")))
PYEOF
    ;;
  *) echo "usage: $0 smoke|bench [B]"; exit 1;;
esac
