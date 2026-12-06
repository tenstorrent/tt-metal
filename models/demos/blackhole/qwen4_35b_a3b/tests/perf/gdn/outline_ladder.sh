#!/bin/bash
# b2-gdn QWEN4_GDN_OUTLINE chip ladder (TRISC binary shrink; UNRUN until a chip slot; sim: sim/run_shrink_matrix.sh): ONE chip, ONE lone job, SIGTERM only, op timeout 30 s.  One flag per run: LVL = 1 or 2.
#   chips.sh acquire b2-gdn <ttl> <chip>;  chips.sh run b2-gdn -- bash <this> smoke|bench LVL [B]
# smoke  snapout_smoke.py rows 4 / 8 (p3) with QWEN4_GDN_OUTLINE=LVL, 2 chained steps, each COMPARED with the STOCK sim digests (sim/snapout/digests_r*_p3.json); no watcher (gdn_step does not fit the kernel config buffer with it)
# bench  wp1_bench.py --only R0,RN,RO<LVL>,RN2,RO<LVL>b at B (default 4): replay-only in-situ A/B, alternating windows, profiler off.  D-85 analytic: ~0.17 us per KB of TRISC binary (LVL 1: -5.8 KB, LVL 2: -10.2 KB)
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn; OUT=${OUT:-$D/logs/outline}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-30}
LVL=${2:-2}
case ${1:-smoke} in
  smoke) rc=0
    for rows in 4 8; do
      echo "== snapout_smoke rows=$rows QWEN4_GDN_OUTLINE=$LVL"
      env -u TT_METAL_WATCHER QWEN4_GDN_P3=1 QWEN4_GDN_OUTLINE=$LVL timeout -s TERM 300 "$PY" $T/snapout_smoke.py --label chip_outline${LVL}_r$rows --rows $rows --steps 2 --digests $D/sim/snapout/digests_r${rows}_p3.json 2>&1 | tee "$OUT/smoke_l${LVL}_r$rows.log" | grep -E '^\{"ev": "step"|Error|error'
      [ "${PIPESTATUS[0]}" = 0 ] || rc=1
    done; exit $rc;;
  bench) B=${3:-4}
    env -u TT_METAL_WATCHER QWEN4_GDN_PRESET=p3 QWEN4_GDN_DEPTH_OUT=2 timeout -s TERM 600 "$PY" $T/wp1_bench.py --label outline${LVL}_bench_b$B --rows $B --only R0,RN,RO$LVL,RN2,RO${LVL}b --secs 6 2>&1 | tee "$OUT/bench_l${LVL}_b$B.log" | grep -E '"unit"|wp1_summary|Error|error'
    ;;
  *) echo "usage: $0 smoke|bench LVL [B]"; exit 1;;
esac
