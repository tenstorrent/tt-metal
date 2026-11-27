#!/bin/bash
# run.sh rt,ct,k [--reps R]: the three modes (device lock, profiler on, one board visible)
cd /localdev/mstaletovic/tt-metal; source python_env/bin/activate
rm -rf generated/profiler/.logs
TT_VISIBLE_DEVICES=0 TT_METAL_DEVICE_PROFILER=1 flock /tmp/tt-device.lock timeout 600 python3 ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/zz_mm_bench/mm_bench.py "$@" 2>&1 | grep -E "^rt |Error|error:|Traceback|TT_THROW|TT_FATAL" | grep -v ccache | cut -c1-300 | head -8
