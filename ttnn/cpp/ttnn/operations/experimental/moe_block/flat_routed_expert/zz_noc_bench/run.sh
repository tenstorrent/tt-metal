#!/bin/bash
# run.sh args...: one noc_bench run (device lock, profiler on, one board visible)
cd /localdev/mstaletovic/tt-metal; source python_env/bin/activate
rm -rf generated/profiler/.logs
TT_VISIBLE_DEVICES=0 TT_METAL_DEVICE_PROFILER=1 flock /tmp/tt-device.lock timeout 300 python3 ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/zz_noc_bench/noc_bench.py "$@" 2>&1 | grep -E "^senders|Error|error:|Traceback|TT_THROW|TT_FATAL" | grep -v ccache | cut -c1-300 | head -5
rc=${PIPESTATUS[0]}; [ "$rc" = 124 ] && { echo "TIMEOUT - resetting"; tt-smi -r >/dev/null 2>&1; }
