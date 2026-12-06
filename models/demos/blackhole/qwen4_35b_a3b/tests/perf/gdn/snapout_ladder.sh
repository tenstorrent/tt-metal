#!/bin/bash
# b2-gdn L-A (QWEN4_GDN_SNAPOUT) chip ladder (UNRUN until a chip slot; the sim rungs are sim/run_snapout_sim.sh + snapout_mutants.sh): ONE chip, ONE lone job, SIGTERM only, op timeout 30 s.
#   chips.sh acquire b2-gdn <ttl> <chip>;  chips.sh run b2-gdn -- bash <this> smoke|bench [B]
# smoke  canary first (separate), then snapout_smoke.py rows 1 / 4 / 8 / 16 (p3 preset) and rows 4 / 16 (QWEN4_GDN_P3=0), 2 chained steps, each COMPARED with the sim digests (sim/snapout/digests_*.json)
# bench  wp1_bench.py --only R0,RN,RR,RN2,RR2 at B (default 4): replay-only in-situ per-layer A/B, alternating windows, profiler off, median + min   [D-85 expected saved_us per layer: B=4 12.8, B=8 21.4, B=16 41.4; gate >= 50 %]
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn; OUT=${OUT:-$D/logs/snapout}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-30}
# D-98: WATCH=1 runs the SMOKE under the watcher; TT_METAL_WATCHER=<N> is an interval in SECONDS (1000 dumps only at attach and sees nothing): use 1 and count the dumps.  The CB-bounds
# sanitizer can soft-hang BRISC on an over-read that is harmless without it: if a watcher run hangs say so, then retry once with TT_METAL_WATCHER_DISABLE_CB_SANITIZE=1.  Timing (bench) never runs with the watcher.
[ "${WATCH:-0}" = 1 ] && export TT_METAL_WATCHER=1
wdumps() { local f; f=$(ls -t "${TT_METAL_HOME:-.}"/generated/watcher/watcher.log 2>/dev/null | head -1); echo "watcher dumps: $([ -n "$f" ] && grep -c 'Dump #' "$f" || echo 'log not found')"; }
case ${1:-smoke} in
  smoke) rc=0
    for cfg in "p3 1" "p3 4" "p3 8" "p3 16" "nop3 4" "nop3 16"; do set -- $cfg; p3=1; [ $1 = nop3 ] && p3=0
      echo "== snapout_smoke rows=$2 $1"
      QWEN4_GDN_P3=$p3 timeout -s TERM 300 "$PY" $T/snapout_smoke.py --label chip_snapout_r$2_$1 --rows $2 --steps 2 --digests $D/sim/snapout/digests_r$2_$1.json 2>&1 | tee "$OUT/smoke_r$2_$1.log" | grep -E '^\{"ev": "step"|SNAPOUT|Error|error'
      [ "${PIPESTATUS[0]}" = 0 ] || rc=1
    done; [ "${WATCH:-0}" = 1 ] && wdumps; exit $rc;;
  bench) B=${2:-4}; case $B in 4) E=12.8;; 8) E=21.4;; 16) E=41.4;; *) E=0;; esac
    env -u TT_METAL_WATCHER QWEN4_GDN_PRESET=p3 QWEN4_GDN_DEPTH_OUT=2 timeout -s TERM 600 "$PY" $T/wp1_bench.py --label snapout_bench_b$B --rows $B --only R0,RN,RR,RN2,RR2 --secs 6 2>&1 | tee "$OUT/bench_b$B.log" | grep -E '"unit"|wp1_summary|Error|error'
    "$PY" - "$OUT/bench_b$B.log" "$B" "$E" <<'PYEOF' | tee "$OUT/snapout_gain_b$B.json"
import json, sys
log, B, est = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
s = [json.loads(l) for l in open(log) if l.startswith('{"ev": "wp1_summary"')][-1]
saved = [v for k, v in s.items() if k.startswith("snapout_saved_us_")]
mean = sum(saved) / len(saved)
print(json.dumps(dict(ev="snapout_gain", B=B, tag="replay-only", saved_us_per_layer=round(mean, 2), windows=saved, programs_removed=1,
                      est_saved_us=est, ratio=round(mean / est, 3) if est else None, gate_ratio=0.5, saved_ms_per_round_30_layers=round(mean * 30 / 1000, 3))))
PYEOF
    ;;
  *) echo "usage: $0 smoke|bench [B]"; exit 1;;
esac
