#!/bin/bash
# G-A1 ttsim ladder of the REAL chunked gdn_step round (HOST ONLY, no chip, ~1-3 min per case): real_chunk_check.py on the simulator, state / gated rows / records / stacked ring against the serial chain, over the shapes and advance mixes the model
# sees (B = 4 W = 2 .. 8, B = 8 W = 4; advance vectors with idle lanes, partial and full accepts, all-zero = the first round after a prefill).  The SFPU-solve case may SKIP (simulator support).
# CPU rules of the K-A fork: nice 19, ONE thread (SIM_CORES default 12), one sim at a time.
#   usage: real_chunk_sim.sh [label]      prints one PASS/FAIL/SKIP line per case and a verdict; rc 0 = every case passed
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
TREE=$PWD; L=${1:-rcs_$(date -u +%m%d_%H%MZ)}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; S=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/real_chunk_check.py
SIM=${SIM:-/home/ttuser/ssinghal/qwen4_program/bin/sim.sh}
export PYTHONPATH=$TREE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
rc=0
run() {  # tag optional? args...
  tag=$1; opt=$2; shift 2
  out=$(cd /home/ttuser/ssinghal/qwen4_program && env QWEN4_GDN_OUTLINE=1 nice -n 19 taskset -c ${SIM_CORES:-12} "$SIM" run $tag -t 1500 -- "$PY" "$TREE/$S" --label ${L}_$tag "$@" 2>&1 | grep -E "REAL_CHUNK|\"ev\": \"check\"|Traceback|Error|UnsupportedFunctionality|UndefinedBehavior" | cut -c1-700)
  if echo "$out" | grep -q "REAL_CHUNK PASS"; then echo "PASS $tag $*"
  elif [ "$opt" = optional ] && echo "$out" | grep -q "Unsupported"; then echo "SKIP $tag $* (simulator: $(echo "$out" | grep -o 'Unsupported[^"]*' | head -1))"
  else echo "FAIL $tag $*"; echo "$out"; rc=1; fi
}
run b4w8 required --rows 4 --width 8
run b4w8_full required --rows 4 --width 8 --adv 8,8,8,8 --seed 6
run b4w8_one required --rows 4 --width 8 --adv 1,1,1,1 --seed 7
run b4w8_zero required --rows 4 --width 8 --adv 0,0,0,0 --seed 8
run b4w5 required --rows 4 --width 5
run b4w2 required --rows 4 --width 2 --adv 0,1,2,1
run b8w4 required --rows 8 --width 4
run b4w4_prev8 required --rows 4 --width 4 --prev-width 8 --seed 9
run b4w8_prev2 required --rows 4 --width 8 --prev-width 2 --seed 10
run b4w8_tri optional --rows 4 --width 8 --solve 2
[ $rc = 0 ] && echo "G-A1 REAL CHUNK SIM LADDER PASS" || echo "G-A1 REAL CHUNK SIM LADDER FAIL"
exit $rc
