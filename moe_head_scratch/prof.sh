#!/bin/bash
# Device-profile moe_head on the carve, one case per process; copy the device CSV per case.
cd "$(dirname "$0")/.."; source python_env/bin/activate
D=$1; shift; T=models/demos/deepseek_v3_d_p/tests
export TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=INFO SCRATCH_RUNS=3 TT_METAL_DEVICE_PROFILER=1; unset TT_METAL_ENV
eval "$(python3 -c "from models.demos.deepseek_v3_d_p.tests.attn_res.model.harness import SUBTORUS_4X4_ENV; print(*(f'export {k}={v}' for k,v in SUBTORUS_4X4_ENV.items()), sep=chr(10))")"
for c in "$@"; do
  n=$(echo "$c" | tr -c 'a-z0-9_\n-' '_')
  rm -f generated/profiler/.logs/profile_log_device.csv
  scripts/run_safe_pytest.sh --run-all $T/moe_block/test_zz_glm_head_gather_scratch.py -k "$c" > $D/prof_$n.log 2>&1
  echo "$c rc=$? $(grep -aE '[0-9]+ (passed|failed)' $D/prof_$n.log | tail -1)"; grep -a 'head engine' $D/prof_$n.log | sed 's/.*MoE block/MoE block/' | sort -u
  cp generated/profiler/.logs/profile_log_device.csv $D/prof_$n.csv 2>/dev/null && ls -la $D/prof_$n.csv
done
echo DONE
