#!/bin/bash
set -euo pipefail
T=models/demos/deepseek_v3_d_p/tests/moe_block
mkdir -p "$PROFILE_DIR"
tt-smi -s --snapshot_no_tty >"$PROFILE_DIR/smi.json"
fail=0
function compare_feeders() {
    local first=$1 second=$2
    shift 2
    for n in "$first" "$second";do
        rc=0
        bash "$T/leg.sh" "$n" "$@" || rc=$?
        if [[ $rc != 0 ]];then
            echo "FEEDER_ERR $n $* $rc"
            if [[ $rc == 124 || $rc == 137 || $rc == 134 ]];then exit "$rc";fi
            fail=1
        fi
    done
}
compare_feeders 4 2 xy4 default,uniform,hot 2560,5120,10240 glm53-xy4
compare_feeders 2 4 8x4 default,uniform,hot 2048,2560,5120,8192,10240 glm53-8x4,dsv41_flash-8x4,kimi_k3-8x4
compare_feeders 4 2 xy4 default 5120,10240 kimi_k3-xy4,mistral_large_4-xy4
compare_feeders 2 4 xy4 default 2560 kimi_k3-xy4,mistral_large_4-xy4
compare_feeders 4 2 8x4 default 2560,5120,10240 mistral_large_4-8x4,minimax_m4-8x4
exit "$fail"
