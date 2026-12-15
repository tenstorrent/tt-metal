#!/bin/bash
set -euo pipefail
export LEG=$1 mesh=$2 GATES=$3 SIZES=$4 E2E_ONLY=$5
export TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0 OMP_NUM_THREADS=12
export MOE_DRISC_MPFE=0 FLAT_SVC_NO_MPFE=1 MOE_FLAT_DRISC_DN=0 MOE_FLAT_FUSED_TUNE=1 MOE_RE_POLICY=1
export MOE_FLAT_DRISC_GU=0 MOE_FLAT_SVC_GU=0 FLAT_SVC_GU_DMA_CAP=2 FLAT_SVC_GU_FAN=0
export E2E_BURST_S=0.75 MOE_PERF_RUNS=9
unset FLAT_SVC_MPFE MOE_FLAT_NO_MT2CAP MOE_DRISC_DMA_CAP MOE_BLOCK_SPLIT_ROWS
case "$LEG" in
 m) unset MOE_FLAT_FUSED_TUNE MOE_RE_POLICY ;;
 n) ;;
 o) export MOE_FLAT_DRISC_GU=1 ;;
 f|g) export MOE_FLAT_DRISC_GU=1 MOE_FLAT_SVC_GU=1 ;;
 *) exit 2 ;;
esac
T=models/demos/deepseek_v3_d_p/tests
testfile="$T/moe_block/test_svc.py"
echo "CASE $* $(date -u)"
if [[ $mesh == xy4 ]];then
 "$T/run_subtorus_4x4_tests.sh" --timeout-s 900 "$testfile" -s
else
 python3 -m pytest "$testfile" -k "$mesh" -vv -s --tb=short --timeout=720
fi
