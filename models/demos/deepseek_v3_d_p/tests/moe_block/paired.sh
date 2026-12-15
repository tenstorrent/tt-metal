#!/bin/bash
set -euo pipefail
T=models/demos/deepseek_v3_d_p/tests
testfile=$T/moe_block/test_moe_paired.py
export OMP_NUM_THREADS=12 TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0
export MOE_DRISC_MPFE=0 MOE_FLAT_DRISC_DN=0 MOE_FLAT_FUSED_TUNE=1
export E2E_BURST_S=${E2E_BURST_S:-2}
echo "Running paired profiles $(hostname) $(date -u)"
if [[ -n "${PROFILE_DIR:-}" ]];then
  mkdir -p "$PROFILE_DIR"
  tt-smi -s --snapshot_no_tty >"$PROFILE_DIR/smi.json" || true
fi
rc=0
for mode in ${PROFILE_MODES:-1 0}; do
    export MOE_FLAT_DRISC_GU=$mode
    for shape in ${PROFILE_MESHES:-8x4 xy4}; do
        for gate in ${PROFILE_GATES:-default uniform hot}; do
            unset SIZES E2E_ONLY
            export E2E_ROUTE=$gate
            if [[ $gate != default ]]; then
                if [[ $shape == xy4 ]];then
                    export E2E_ONLY=glm53-xy4 SIZES=2560,10240
                else
                    export E2E_ONLY=dsv41_flash-8x4 SIZES=2048,2560,8192
                fi
            fi
            if [[ ${PROFILE_SCOPE:-all} == priority && $gate == default ]];then
                if [[ $shape == xy4 ]];then export E2E_ONLY=glm53-xy4,kimi_k3_1-xy4;else export E2E_ONLY=dsv41_flash-8x4;fi
            fi
            echo "MoE $mode $shape $gate $(date -u)"
            if [[ $shape == xy4 ]];then
                "$T"/run_subtorus_4x4_tests.sh --timeout-s 2700 "$testfile" -s || rc=1
            else
                python3 -m pytest "$testfile" -k 8x4 -vvv -s --tb=short --timeout=2400 || rc=1
            fi
        done
    done
done
exit "$rc"
