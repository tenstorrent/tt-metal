#!/bin/bash
# b2-gdn QWEN4_GDN_TAPS_PACKED (E1) chip ladder (UNRUN until a chip slot; sim: sim/run_taps_sim.sh + run_taps_mutants.sh): ONE chip, ONE lone job, SIGTERM only, op timeout 30 s.
#   chips.sh acquire b2-gdn <ttl> <chip>;  chips.sh run b2-gdn -- bash <this> smoke|bench [B]
# smoke  snapout_smoke.py rows 4 / 8 / 16 (p3) with QWEN4_GDN_TAPS_PACKED=1, 2 chained steps, each COMPARED with the STOCK sim digests (sim/snapout/digests_r*_p3.json); no watcher (gdn_step does not fit the kernel config buffer with it)
# bench  wp1_bench.py --only R0,RN,RT,RN2,RT2 at B (default 4): replay-only in-situ A/B (alone), then R0,RR,RTR,RR2,RTR2 (on top of L-A), alternating windows, profiler off.  D-85 analytic 4.5 us per layer, gate >= 2.3
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn; OUT=${OUT:-$D/logs/taps}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-30}
case ${1:-smoke} in
  smoke) rc=0
    for rows in 4 8 16; do
      echo "== snapout_smoke rows=$rows QWEN4_GDN_TAPS_PACKED=1"
      env -u TT_METAL_WATCHER QWEN4_GDN_P3=1 QWEN4_GDN_TAPS_PACKED=1 timeout -s TERM 300 "$PY" $T/snapout_smoke.py --label chip_taps_r$rows --rows $rows --steps 2 --digests $D/sim/snapout/digests_r${rows}_p3.json 2>&1 | tee "$OUT/smoke_r$rows.log" | grep -E '^\{"ev": "step"|Error|error'
      [ "${PIPESTATUS[0]}" = 0 ] || rc=1
    done; exit $rc;;
  bench) B=${2:-4}
    for set in "RN,RT,RN2,RT2" "RR,RTR,RR2,RTR2"; do
      tag=$(echo "$set" | cut -d, -f2)
      env -u TT_METAL_WATCHER QWEN4_GDN_PRESET=p3 QWEN4_GDN_DEPTH_OUT=2 timeout -s TERM 600 "$PY" $T/wp1_bench.py --label taps_${tag}_b$B --rows $B --only R0,$set --secs 6 2>&1 | tee "$OUT/bench_${tag}_b$B.log" | grep -E '"unit"|wp1_summary|Error|error'
    done;;
  *) echo "usage: $0 smoke|bench [B]"; exit 1;;
esac
