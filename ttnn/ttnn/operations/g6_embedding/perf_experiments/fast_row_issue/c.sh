#!/usr/bin/env bash
# usage: c.sh <variant> [pytest -k expr]  -> bit-exact sweep over every LOOSE_CASES + INPUTS entry
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; source python_env/bin/activate 2>/dev/null
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
D=ttnn/ttnn/operations/g6_embedding/perf_experiments/fast_row_issue
G=generated/meta/g6_embedding/fast_row_issue; mkdir -p $G $D/logs; cp $D/fri_correct.py $G/fri_correct.py
v=$1; shift
FRI_DIR=${FRI_DIR:-$PWD/$D} FRI_VARIANT=$v timeout 3000 scripts/run_safe_pytest.sh --run-all $G/fri_correct.py "$@" > $D/logs/correct_v$v.log 2>&1
echo "rc=$?"; grep -a "passed\|failed\|error" $D/logs/correct_v$v.log | tail -3
