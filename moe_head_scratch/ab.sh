#!/bin/bash
# A/B an env switch on the carve: test_moe_block_perf (moe_head device time) for the packed cases, each setting twice;
# then accuracy with the switch on. Usage: ab.sh OUTDIR ENVVAR "k-expr perf" "k-expr accuracy"
cd "$(dirname "$0")/.."; source python_env/bin/activate
D=$1; V=$2; KP=$3; KA=$4; T=models/demos/deepseek_v3_d_p/tests; mkdir -p $D
export TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=INFO; unset TT_METAL_ENV TT_METAL_DEVICE_PROFILER
eval "$(python3 -c "from models.demos.deepseek_v3_d_p.tests.attn_res.model.harness import SUBTORUS_4X4_ENV; print(*(f'export {k}={v}' for k,v in SUBTORUS_4X4_ENV.items()), sep=chr(10))")"
for i in 1 2; do for mode in off on; do
  if [ $mode = on ]; then export $V=1; else unset $V; fi
  scripts/run_safe_pytest.sh --run-all "$T/moe_block/test_moe_block_models.py::test_moe_block_perf" -k "$KP" > $D/perf_${mode}_$i.log 2>&1
  echo "$mode run $i rc=$?"; grep -aE "moe_head: (ok|faster|slow)|PERF.*moe_head.*(FAIL|over)" $D/perf_${mode}_$i.log | sed -E 's/.*PERF //' | cut -c1-140 | sort -u
done; done
export $V=1
scripts/run_safe_pytest.sh --run-all "$T/moe_block/test_moe_block_models.py" -k "$KA" > $D/acc_on.log 2>&1
echo "accuracy (on) rc=$? $(grep -aE '[0-9]+ (passed|failed)' $D/acc_on.log | tail -1)"
unset $V; echo DONE
