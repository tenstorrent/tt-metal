#!/bin/bash
# G-G1b decode run: = demo_runs/run_e4m3_v6.sh (same tree env recipe, same env json, same demo flags) with the tap wrapper in place of decode_demo.py.  Run under chips.sh (all four chips, task demo-e4m3: the warm JIT cache of the demo runs).
# usage: g1_run_decode.sh <B> <env.json> <prompts.json> <cap> <dump.pt> [extra demo args]
B=$1; ENVJ=$2; PF=$3; CAP=$4; DUMP=$5; shift 5
TB=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_g}; TA=/home/ttuser/ssinghal/wt/qwen4_merged_build
export PATH=/home/ttuser/ssinghal/main/tt-metal/python_env/bin:$PATH
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh $TB $TA
cd $TB
eval "$(python3 -c "import json;print(' '.join(f'export {k}={v!r}' for k,v in json.load(open('$ENVJ')).items()))")"
export QWEN4_DFL_TAPS_OUT=$DUMP
exec python models/demos/blackhole/qwen4_35b_a3b/tests/perf/taps/g1_decode_taps.py --ring --mtp --live $B --users $B --prefill sp4 --prompts-file $PF --prompt-len $CAP --new-tokens 128 --context 1048576 --trace-mb 1024 --root ${WROOT:-/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1} "$@"
