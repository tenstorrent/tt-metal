#!/bin/bash
# G-A0c "where do the ~26 us/layer above the model go" window (coordinator, 2026-12-15): ONLY the chunked census stub (Part B of rows_full_ga0bc_window_v2.sh), ONE chip, ONE lone job, SIGTERM only, op timeout 60 s,
# budget guard BUDGET_S (default 900 s: every step runs under `timeout` = min(nominal, what is left - 60 s) and is SKIPPED when its minimum is not left).  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ga0bc 45 2
#   bin/chips.sh run ga0bc -- bash <this file> [label]          # env: see below
#   bin/chips.sh release ga0bc ; bin/receipt.sh
# It always runs with QWEN4_GDN_OUTLINE=1 (the TRISC text of the chunked build does not fit otherwise).  Defaults = the attribution run:
#   VARIANTS_A  the cells at REPS_A (B = 4): chunk (the measured baseline), chunk+1 (writer reordered: state + records out first, one barrier), then ``chunk@N`` = the stub with the stages of bit N SKIPPED (garbage results, CB protocol kept):
#               compute 1 conv shifts, 2 commit pass, 4 KS / QS, 8 K^T + grams, 16 gate chain, 32 E, 64 L / QKE, 128 R, 256 solve, 512 U, 1024 record pack, 2048 o;  writer / reader 4096 record NoC writes, 8192 state write,
#               16384 o merge, 32768 mask build;  4095 = every compute stage, 61440 = writer + reader bits, 65535 = all.  (t(chunk) - t(chunk@N) = the time of the stages of N on the critical path.)
#   VARIANTS_B / REPS_B  the slope cells (default chunk,chunk+1 at R = 4, 5, 8 B = 4 and R = 4 B = 8 are taken from REPS_B / ROWS_B)
#   SMOKE=1     run the chunked smoke (state, rows, records vs the serial chain) first on B = 4 R = 8 with QWEN4_GDN_CHUNK_OPT = SMOKE_OPT (default 1): a numerics failure stops the window; SMOKE=2 also B = 4 R = 5 and B = 8 R = 4
#   QWEN4_GDN_CHUNK_OPT bits (real variants, results unchanged; a variant ``chunk+N`` / the smoke take their sum): 1 writer issues state + record writes before the o wait, one barrier; 2 (needs 1) the writer builds the replay row tiles + masks (unrolled fills);
#               4 o pushed tile by tile + merged as it lands; 8 one conv init + no redundant pack reconfig; 16 two-tile DST sections (transposes, R, o); 32 cu / e^cum / beta e^cum in one section; 64 fused Neumann sections.  127 = all.
#   a trailing ``!`` on a variant (``chunk+127!``) = QWEN4_GDN_FILL_UNROLL=1, the production lever F1 (ON by default at B = 4 | 8 in model.py); without it F1 is whatever the environment says (off: the pre-registered G-A0c figures)
# A FAIL / hang stops the window (rc != 0); no run is retried here.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
L=${1:-ga0abl_$(date -u +%m%d_%H%MZ)}
BUDGET=${BUDGET_S:-900}; T0=$(date +%s)
VARIANTS_A=${VARIANTS_A:-chunk,chunk+1,chunk@1,chunk@2,chunk@4,chunk@8,chunk@16,chunk@32,chunk@64,chunk@128,chunk@256,chunk@512,chunk@1024,chunk@2048,chunk@4096,chunk@8192,chunk@16384,chunk@32768,chunk@4095,chunk@61440,chunk@65535}
REPS_A=${REPS_A:-8}; ROWS_A=${ROWS_A:-4}
VARIANTS_B=${VARIANTS_B:-chunk,chunk+1}; REPS_B=${REPS_B:-4,5,8}; ROWS_B=${ROWS_B:-4,8}
SMOKE=${SMOKE:-0}; SMOKE_OPT=${SMOKE_OPT:-1}
SECS=${SECS:-10}
export PYTHONPATH=$PWD TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} QWEN4_GDN_OUTLINE=1
left() { echo $((BUDGET - ($(date +%s) - T0))); }
rc=0
# step NAME NOMINAL_S MIN_LEFT_S FILTER cmd...   -> prints the lines of the command's output matching FILTER; sets STEP_RC; SKIPS (STEP_RC=99) when MIN_LEFT_S is not left
step() {
  local name=$1 nom=$2 need=$3 filt=$4; shift 4
  local l; l=$(left)
  if [ "$l" -lt "$need" ]; then echo "SKIP $name: ${l}s left of the ${BUDGET}s budget, needs ${need}s"; STEP_RC=99; return 0; fi
  local t=$((l - 60 < nom ? l - 60 : nom))
  echo "STEP $name (limit ${t}s, ${l}s left)"
  timeout -s TERM "$t" "$@" 2>&1 | grep --line-buffered -E "$filt" | cut -c1-900
  STEP_RC=${PIPESTATUS[0]}
  echo "END $name rc=$STEP_RC ($(left)s left)"
}
BENCH='^\{"ev": "(ga0b|ga0c|closed)"'
if [ "$SMOKE" != 0 ]; then
  for cell in 4:8 $([ "$SMOKE" = 2 ] && echo 4:5 8:4); do
    step smoke_b${cell/:/r} 300 200 'ROWS_FULL|Traceback|Error' env QWEN4_GDN_DEPTH_OUT=1 QWEN4_GDN_CHUNK_OPT=$SMOKE_OPT "$PY" $T/rows_full_smoke.py --label ${L}_smoke_${cell/:/_} --rows ${cell%:*} --reps ${cell#*:} --modes 0:0:1
    [ "$STEP_RC" = 0 ] || { echo "WINDOW STOP: smoke $cell failed or was skipped (rc=$STEP_RC): no timing from a stub that is not known to be correct"; exit 3; }
  done
fi
echo "== attribution cells, $(date -u +%H:%MZ): B=$ROWS_A R=$REPS_A $VARIANTS_A"
step bench_a 600 300 "$BENCH" "$PY" $T/rows_full_bench.py --label ${L}_a --rows "$ROWS_A" --reps "$REPS_A" --variants "$VARIANTS_A" --depth-out 1 --secs "$SECS"
[ "$STEP_RC" = 0 ] || rc=1
if [ -n "$VARIANTS_B" ] && [ "$VARIANTS_B" != none ]; then
  echo "== slope cells, $(date -u +%H:%MZ): B=$ROWS_B R=$REPS_B $VARIANTS_B"
  step bench_b 600 240 "$BENCH" "$PY" $T/rows_full_bench.py --label ${L}_b --rows "$ROWS_B" --reps "$REPS_B" --variants "$VARIANTS_B" --depth-out 1 --secs "$SECS"
  [ "$STEP_RC" = 0 ] || [ "$STEP_RC" = 99 ] || rc=1
fi
echo "WINDOW DONE rc=$rc elapsed $(($(date +%s) - T0))s"
exit $rc
