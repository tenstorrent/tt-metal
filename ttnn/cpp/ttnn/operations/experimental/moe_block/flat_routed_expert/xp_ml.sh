#!/bin/bash
# usage: xp_ml.sh tag "ENV=.." rows -> wait accounting of the gate/up compute (median over cores), us, whole call
D=ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert
cd /localdev/mstaletovic/tt-metal
tag=$1; e=$2; rows=$3
env $e XP_ROWS=$rows TT_METAL_DEVICE_PROFILER=1 PYTHONPATH=$D:. scripts/run_safe_pytest.sh --run-all $D/xp_ml.py -q -s > $D/xp_runs/$tag.log 2>&1
cp generated/profiler/.logs/profile_log_device.csv $D/xp_runs/$tag.csv
echo "$tag ($rows rows, $e)"; python3 -I $D/xbf16_parse.py $D/xp_runs/$tag.csv | grep GU
