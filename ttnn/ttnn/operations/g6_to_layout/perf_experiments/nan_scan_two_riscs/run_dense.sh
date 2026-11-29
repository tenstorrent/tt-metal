#!/usr/bin/env bash
# run_dense.sh <kernel dir relative to this dir> <defines or -> [extra pytest args]
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
X=ttnn/ttnn/operations/g6_to_layout/perf_experiments/nan_scan_two_riscs
P=ttnn/ttnn/operations/g6_to_layout/perf_experiments/p4_coordinator
kdir=$1 defs=$2; shift 2
[ "$defs" = "-" ] && defs=""
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$P G6_P4_KERNELS=$PWD/$X/$kdir G6_ABL_DEFINES=$defs
scripts/run_safe_pytest.sh --run-all $X/test_nan_dense.py -p p4_plugin --import-mode=prepend "$@"
