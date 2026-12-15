#!/bin/bash
# G-A0b chip window (DFLASH2_PLAN.md K-A first gate): ONE chip, ONE lone job, SIGTERM only, ~15 min of device time, op timeout 60 s.  READY, NOT LAUNCHED.  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/watch_local.sh | tail -n1        # claims=[] foreign=0 (or only the chips this window takes)
#   bin/chips.sh acquire ga0b 25 2                                                  # ONE chip (2 = card B; any free chip will do)
#   bin/chips.sh run ga0b -- bash <this file> [label]                              # label default ga0b_<date>
#   bin/chips.sh release ga0b
# Needs the same tree state the ttsim ladder passed (tests/perf/gdn/rows_full_sim_matrix.sh) and the off-path proof (rows_full_offpath.sh).  Both are host only and already green.
# 1. smoke on silicon (rows_full_smoke.py, the script the simulator passed): B = 4 R = 8 modes 1,3,3:3,7:7 at DEPTH_OUT=1 (the combinations the ttsim ladder passed) and 5,7 at DEPTH_OUT=2 (V1 double-buffers the state out), then B = 8 R = 4 modes 1,3.
#    A smoke FAIL stops the window (no timing from a broken proxy).
# 2. bench (rows_full_bench.py): per-layer time in trace replay, alternating windows, B = 4 at R = 2, 4, 8 and B = 8 at R = 4, variants stub (the G-A0 recurrence-only reference), 1:0 (per-row work), 3:0 (+ V2 records),
#    3:3 (+ V2 replay of 3 pending rows); then the V1 snapshot variant 5:0 in its own run at DEPTH_OUT=2.
# PASS RULES (pre-registered, printed by the bench per cell as meets_target / beyond_stop plus the t8 / slope below):
#   OLD G-A0b rule (KSPEC_KERNEL_PLAN s6; DFLASH2_PLAN 3.2): PASS = t_8 <= 200 us and slope <= 17 us/row/layer with the per-row work and the records in; FAIL_STOP = t_8 > 300 us or slope > 25.5 (ends the SEQUENTIAL
#   multi-row route; the chunked / WY real kernel of KA_DESIGN.md is not judged by this proxy).
#   V1 vs V2: build V1 (snapshots) first iff t_8(5:0, DEPTH_OUT=2) <= 200 us, else V2 (records + replay: 3:0 / 3:3).  V2 is the default for the real kernel (D-716: no S_1..S_{W-1} writes) unless V1 wins by > 10 us/layer.
#   c-minimization line (D-716, informational for the sequential proxy, BINDING for the real kernel's G-A1): slope <= 6 us/row/layer, stop > 13.  The proxy's extras_us_per_row (= slope(variant) - slope(stub)) is the number to read.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
L=${1:-ga0b_$(date -u +%m%d_%H%MZ)}
export PYTHONPATH=$PWD TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60}
smoke() {  # tag rows reps modes depth_out
  QWEN4_GDN_DEPTH_OUT=$5 timeout -s TERM 400 "$PY" $T/rows_full_smoke.py --label ${L}_smoke_$1 --rows $2 --reps $3 --modes $4 2>&1 | grep -E "ROWS_FULL|Traceback|Error" | cut -c1-300
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "G-A0b window STOP: smoke $1 failed (no timing taken)"; exit 3; }
}
smoke b4r8 4 8 1,3,3:3,7:7 1
smoke b4r8_v1 4 8 5,7 2
smoke b8r4 8 4 1,3 1
timeout -s TERM 1200 "$PY" $T/rows_full_bench.py --label ${L}_bench --rows 4,8 --reps 2,4,8 --variants stub,1:0,3:0,3:3 --depth-out 1 --secs 12 2>&1 | grep -E '^\{"ev": "(ga0b|closed)"' | cut -c1-900
rc=${PIPESTATUS[0]}
timeout -s TERM 600 "$PY" $T/rows_full_bench.py --label ${L}_bench_v1 --rows 4 --reps 2,4,8 --variants 5:0 --depth-out 2 --secs 12 2>&1 | grep -E '^\{"ev": "(ga0b|closed)"' | cut -c1-900
[ "${PIPESTATUS[0]}" = 0 ] || rc=1
exit $rc
