#!/bin/bash
# b2-gdn L-B (QWEN4_GDN_ROWBASE) chip ladder (UNRUN until a chip slot; the sim rungs are sim/run_rowbase_sim.sh + rowbase_mutants.sh): ONE chip, ONE lone job, SIGTERM only, op timeout 30 s.
#   chips.sh acquire b2-gdn <ttl> <chip>;  chips.sh run b2-gdn -- bash <this> smoke|bench [B]
# smoke  canary first (separate), then rowbase_smoke.py rows 1 / 4 / 8 / 16 (p3 preset, with L-A), rows 4 / 16 (QWEN4_GDN_P3=0), rows 4 / 16 (L-B alone), 2 chained steps, each COMPARED with the sim digests (sim/rowbase/digests_*.json)
# bench  wp1_bench.py at B (default 4): replay-only in-situ per-layer A/B, alternating windows, profiler off, median + min: L-B alone (R0,RN,RW,RN2,RW2) and on top of L-A (R0,RR,RX,RR2,RX2)
#        [D-85 expected saved_us per layer: B=4 9.0 (6 us shift kernels + 1.5 x 3 - 1.5 for the reader's row shift); gate >= 50 %]
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn; OUT=${OUT:-$D/logs/rowbase}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-30}
# D-98: WATCH=1 runs the SMOKE under the watcher; TT_METAL_WATCHER=<N> is an interval in SECONDS (1000 dumps only at attach and sees nothing): use 1 and count the dumps.  The CB-bounds
# sanitizer can soft-hang BRISC on an over-read that is harmless without it: if a watcher run hangs say so, then retry once with TT_METAL_WATCHER_DISABLE_CB_SANITIZE=1.  Timing (bench) never runs with the watcher.
[ "${WATCH:-0}" = 1 ] && export TT_METAL_WATCHER=1
wdumps() { local f; f=$(ls -t "${TT_METAL_HOME:-.}"/generated/watcher/watcher.log 2>/dev/null | head -1); echo "watcher dumps: $([ -n "$f" ] && grep -c 'Dump #' "$f" || echo 'log not found')"; }
case ${1:-smoke} in
  smoke) rc=0
    for cfg in "p3 1 1" "p3 4 1" "p3 8 1" "p3 16 1" "nop3 4 1" "nop3 16 1" "p3 4 0" "p3 16 0"; do set -- $cfg; p3=1; [ $1 = nop3 ] && p3=0
      echo "== rowbase_smoke rows=$2 $1 snapout=$3"
      QWEN4_GDN_P3=$p3 timeout -s TERM 300 "$PY" $T/rowbase_smoke.py --label chip_rowbase_r$2_$1_s$3 --rows $2 --steps 2 --snapout $3 --digests $D/sim/rowbase/digests_r$2_$1_s$3.json 2>&1 | tee "$OUT/smoke_r$2_$1_s$3.log" | grep -E '^\{"ev": "step"|ROWBASE|Error|error'
      [ "${PIPESTATUS[0]}" = 0 ] || rc=1
    done; [ "${WATCH:-0}" = 1 ] && wdumps; exit $rc;;
  bench) B=${2:-4}; case $B in 4) E=9.0;; *) E=0;; esac  # only B = 4 has a D-85 expectation; B = 8 / 16 are informational
    for only in "R0,RN,RW,RN2,RW2" "R0,RR,RX,RR2,RX2"; do tag=$(echo $only | cut -d, -f2,3 | tr -d ,)
      env -u TT_METAL_WATCHER QWEN4_GDN_PRESET=p3 QWEN4_GDN_DEPTH_OUT=2 timeout -s TERM 600 "$PY" $T/wp1_bench.py --label rowbase_bench_${tag}_b$B --rows $B --only $only --secs 6 2>&1 | tee "$OUT/bench_${tag}_b$B.log" | grep -E '"unit"|wp1_summary|Error|error'
      "$PY" - "$OUT/bench_${tag}_b$B.log" "$B" "$E" "$tag" <<'PYEOF' | tee "$OUT/rowbase_gain_${tag}_b$B.json"
import json, sys
log, B, est, tag = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
s = [json.loads(l) for l in open(log) if l.startswith('{"ev": "wp1_summary"')][-1]
saved = [v for k, v in s.items() if k.startswith("rowbase_saved_us_")]
mean = sum(saved) / len(saved)
print(json.dumps(dict(ev="rowbase_gain", base=tag, B=B, tag="replay-only", saved_us_per_layer=round(mean, 2), windows=saved, programs_removed=3,
                      est_saved_us=est, ratio=round(mean / est, 3) if est else None, gate_ratio=0.5, saved_ms_per_round_30_layers=round(mean * 30 / 1000, 3))))
PYEOF
    done;;
  *) echo "usage: $0 smoke|bench [B]"; exit 1;;
esac
