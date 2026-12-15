#!/bin/bash
# G-A0b ttsim ladder (HOST ONLY, no chip, ~20-60 s per case): B=4 at R = 4, 6, 8 and B=8 at R = 4 (B * R <= 32; B = 8 at R = 8 is 64 rows, no program supports it), every mode of the proxy (per-row, + records,
# + snapshots, + both, + replay passes), plus the V1 double-buffered output CBs (QWEN4_GDN_DEPTH_OUT=2, snapshot modes only).  CPU rules: nice 19, cores 4-7, one sim at a time.
#   usage: rows_full_sim_matrix.sh [label]          prints one PASS/FAIL line per case and a final verdict; rc 0 = every case passed
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
TREE=$PWD; L=${1:-gafull_sim_$(date -u +%m%d_%H%MZ)}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; S=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/rows_full_smoke.py
SIM=${SIM:-/home/ttuser/ssinghal/qwen4_program/bin/sim.sh}
export PYTHONPATH=$TREE
rc=0
run() {  # tag rows reps modes [env...]
  tag=$1; rows=$2; reps=$3; modes=$4; shift 4
  out=$(cd /home/ttuser/ssinghal/qwen4_program && env "$@" nice -n 19 taskset -c ${SIM_CORES:-4-7} "$SIM" run $tag -t 900 -- "$PY" "$TREE/$S" --label ${L}_$tag --rows $rows --reps $reps --modes $modes 2>&1 | grep -E "ROWS_FULL|\"ev\": \"mode\"|Traceback|Error" | cut -c1-330)
  echo "$out" | grep -q "ROWS_FULL PASS" && echo "PASS $tag rows=$rows R=$reps modes=$modes $*" || { echo "FAIL $tag rows=$rows R=$reps modes=$modes $*"; echo "$out"; rc=1; }
}
run b4r4 4 4 1,3,5,7,3:3 A=1
run b4r6 4 6 1,3,5,7,3:3,7:5 A=1
run b4r8 4 8 1,3,5,7,3:3,7:7 A=1
run b8r4 8 4 1,3,5,7,3:3 A=1
run b4r8_d2 4 8 5,7 QWEN4_GDN_DEPTH_OUT=2
run b8r4_d2 8 4 5,7 QWEN4_GDN_DEPTH_OUT=2
[ $rc = 0 ] && echo "G-A0b SIM LADDER PASS" || echo "G-A0b SIM LADDER FAIL"
exit $rc
