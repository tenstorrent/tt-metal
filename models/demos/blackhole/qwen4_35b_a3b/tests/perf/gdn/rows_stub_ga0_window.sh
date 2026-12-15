#!/bin/bash
# G-A0 chip window (KSPEC_KERNEL_PLAN.md s6 gate 2): ONE chip, ONE lone job, SIGTERM only, ~10 min of device time, op timeout 60 s.  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/watch_local.sh | tail -n1        # claims=[] foreign=0 (or only the chips this window takes)
#   bin/chips.sh acquire ga0 25 2                                                   # ONE chip (2 = card B; any free chip will do)
#   bin/chips.sh run ga0 -- bash <this file> [label]                               # label default ga0_<date>
#   bin/chips.sh release ga0
# 1. smoke on silicon (the same rows_stub_smoke.py the simulator passed): R = 1, 2, 4, 8 at B = 4 and 8; R > 1 bit-equal to R = 1.  A smoke FAIL stops the window (no timing from a broken stub).
# 2. bench: per-layer time t_R at B = 4 and 8 in trace replay, alternating windows; PASS = t_8 <= 200 us and slope <= 17 us/layer; > 1.5x either = FAIL_STOP (ends the multi-row GDN track).
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
L=${1:-ga0_$(date -u +%m%d_%H%MZ)}
export PYTHONPATH=$PWD TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60}
for rows in 4 8; do
  timeout -s TERM 300 "$PY" $T/rows_stub_smoke.py --label ${L}_smoke_b$rows --rows $rows --reps 1,2,4,8 2>&1 | tail -n 3 | cut -c1-240
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "G-A0 window STOP: smoke rows=$rows failed (no timing taken)"; exit 3; }
done
timeout -s TERM 900 "$PY" $T/rows_stub_bench.py --label ${L}_bench --rows 4,8 --reps 1,2,4,8 --secs 12 2>&1 | grep -E '^\{"ev": "(ga0|closed)"' | cut -c1-900
exit "${PIPESTATUS[0]}"
