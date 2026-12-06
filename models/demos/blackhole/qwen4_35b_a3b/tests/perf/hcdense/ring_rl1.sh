#!/bin/bash
# F-HC R-in-L1 RING RUNG 0 driver (<= 20 min of ring):  ring_rl1.sh <chips.sh task that holds chips 0,1,2,3> [outdir]   (env RING_ARGS = extra ring_rl1.py arguments)
#   1. canary (1 chip, own process)
#   2. main A/B (tracking OFF, timing): B 4,32, ABSORB off vs ABSORB + QWEN4_HC_R_L1=1, 1x4 ring, 40 layers: lowest-L1 samples around every all_reduce / at every GDN launch
#      (gate lowest - 866240 >= 8192), bit-equal off==on and eager==traced, replay-only A/B, post-capture L1 canary           timeout 900 s (budget 840 s)
#   3. canary
#   4. tracker (TT_METAL_TRACE_ALLOC_TRACKING=1, report-only): B 4, 1 traced run per config: unsafe-buffer counts off vs on + the canary   timeout 330 s (budget 240 s)
#   5. canary
# Run it from the tree under test (it uses the checkout it sits in); it does not claim chips: the caller holds the claim (chips.sh acquire <task> 25 0 1 2 3).
# SIGTERM only; rc 124 / 143 = HANG: stop, no retry (the coordinator owns warm_reset).  Flags stay at their defaults except the two the A/B toggles.
TASK=${1:?usage: ring_rl1.sh <task> [outdir]}; D=${2:-/home/ttuser/ssinghal/qwen4_program/b2/b2-hcdense/f_hc/ring}; X=${RING_ARGS:-}  # RING_ARGS: extra ring_rl1.py arguments
WT=$(cd "$(dirname "$0")/../../../../../../.." && pwd)
P=${PYTHON:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
T=models/demos/blackhole/qwen4_35b_a3b/tests/perf
CH=/home/ttuser/ssinghal/qwen4_program/bin/chips.sh
mkdir -p "$D"; cd "$WT" || exit 2
echo "tree $WT commit $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) dirty files"
unset QWEN4_HC_ABSORB QWEN4_HC_R_L1 QWEN4_HC_R_INPLACE QWEN4_AR_PACK QWEN4_B TT_METAL_WATCHER TT_METAL_TRACE_ALLOC_TRACKING TT_METAL_ENABLE_L1_DATA_CACHE_RISCVS
run() { local name=$1 to=$2; shift 2
  PYTHONPATH=$WT timeout -s TERM $to $CH run "$TASK" -- "$@" > "$D/$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%H:%M:%S) $name rc=$rc"; grep -E '"ev": "(verdict|gain|STOP|EXC|done|tracker_report)"' "$D/$name.log" | cut -c1-500 | tail -12
  return $rc; }
canary() { PYTHONPATH=$WT timeout -s TERM 90 $CH run "$TASK" -- $P $T/moefront/canary.py > "$D/canary_$1.log" 2>&1; echo "canary after $1: $(grep -h CANARY "$D/canary_$1.log" | tail -1)"; }
hang() { [ $1 -eq 124 -o $1 -eq 143 ] && echo "HANG in $2: stop, report, no retry"; }
canary start
run main 900 $P $T/hcdense/ring_rl1.py --b 4,32 --steps 8 --repeat 2 --budget-s 840 --out "$D/main.jsonl" $X; rc1=$?
canary main; hang $rc1 main
[ $rc1 -eq 124 -o $rc1 -eq 143 ] && exit $rc1
run tracker 330 env TT_METAL_TRACE_ALLOC_TRACKING=1 $P $T/hcdense/ring_rl1.py --tracker --b 4 --steps 8 --repeat 1 --budget-s 240 --out "$D/tracker.jsonl" $X; rc2=$?
canary tracker; hang $rc2 tracker
echo "RING RUNG 0 DONE main rc=$rc1 tracker rc=$rc2 (logs $D)"
exit $(( rc1 | rc2 ))
