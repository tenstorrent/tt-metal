#!/bin/bash
# G-A0c ttsim ladder (HOST ONLY, no chip, ~1-3 min per case): the chunked / WY census stub is a REAL chunk (real data flow), so it is checked against the serial chain: B=4 at R = 4, 5, 8 and B=8 at R = 4, with the Neumann
# solve (QWEN4_GDN_ROWS_CHUNKED_STUB=1) and, where the simulator supports it, the SFPU solve (=2, ``triangle_solve_tile``).  QWEN4_GDN_OUTLINE=1 is required (the TRISC text of the stub does not fit the kernel config buffer otherwise).
# CPU rules of the K-A fork: nice 19, SIM_CORES (default 12,13: <= 2 threads), one sim at a time.
#   usage: rows_full_chunk_sim.sh [label]      prints one PASS/FAIL/SKIP line per case and a verdict; rc 0 = every case passed (the SFPU-solve cases may SKIP: simulator support)
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
TREE=$PWD; L=${1:-gac_sim_$(date -u +%m%d_%H%MZ)}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; S=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/rows_full_smoke.py
SIM=${SIM:-/home/ttuser/ssinghal/qwen4_program/bin/sim.sh}
export PYTHONPATH=$TREE OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
rc=0
run() {  # tag rows reps chunked [optional]
  tag=$1; rows=$2; reps=$3; ch=$4; opt=${5:-}
  out=$(cd /home/ttuser/ssinghal/qwen4_program && env QWEN4_GDN_OUTLINE=1 A=1 nice -n 19 taskset -c ${SIM_CORES:-12,13} "$SIM" run $tag -t 1500 -- "$PY" "$TREE/$S" --label ${L}_$tag --rows $rows --reps $reps --modes 0:0:$ch 2>&1 | grep -E "ROWS_FULL|\"ev\": \"mode\"|Traceback|Error|UnsupportedFunctionality|UndefinedBehavior" | cut -c1-400)
  if echo "$out" | grep -q "ROWS_FULL PASS"; then echo "PASS $tag rows=$rows R=$reps chunked=$ch"
  elif [ -n "$opt" ] && echo "$out" | grep -q "Unsupported"; then echo "SKIP $tag rows=$rows R=$reps chunked=$ch (simulator: $(echo "$out" | grep -o 'Unsupported[^"]*' | head -1))"
  else echo "FAIL $tag rows=$rows R=$reps chunked=$ch"; echo "$out"; rc=1; fi
}
run b4r4 4 4 1
run b4r5 4 5 1
run b4r8 4 8 1
run b8r4 8 4 1
run b4r4_tri 4 4 2 optional
run b4r8_tri 4 8 2 optional
[ $rc = 0 ] && echo "G-A0c SIM LADDER PASS" || echo "G-A0c SIM LADDER FAIL"
exit $rc
