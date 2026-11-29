#!/bin/bash
# moe_head A/B in one bring-up: hx.sh OUTLOG "-k expr" [ENV=...]  (HEAD_EXP_VARIANTS etc. from the env)
cd "$(dirname "$0")/.."; source python_env/bin/activate
L=$1; K=$2; shift 2
export TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=INFO; unset TT_METAL_ENV TT_METAL_DEVICE_PROFILER
eval "$(python3 -c "from models.demos.deepseek_v3_d_p.tests.attn_res.model.harness import SUBTORUS_4X4_ENV; print(*(f'export {k}={v}' for k,v in SUBTORUS_4X4_ENV.items()), sep=chr(10))")"
for e in "$@"; do export "$e"; done
t0=$(date +%s)
taskset -c 0,3-32,35-63 scripts/run_safe_pytest.sh --run-all models/demos/deepseek_v3_d_p/tests/moe_block/test_zz_head_exp_scratch.py -k "$K" > $L 2>&1
echo "rc=$? $(( $(date +%s) - t0 )) s"; grep -a "HEADEXP" $L | sed 's/.*HEADEXP/HEADEXP/'; grep -aE "Error|FAILED" $L | head -5
