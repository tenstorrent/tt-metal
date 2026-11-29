#!/bin/bash
# Host block time A/B: MOE_HEAD_LOGITS_FIRST=0 (old rule for K3 carve) vs unset (new rule), K3 carve multi-chunk, x2.
cd "$(dirname "$0")/.."; source python_env/bin/activate; D=$1; mkdir -p $D
export TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR
eval "$(python3 -c "from models.demos.deepseek_v3_d_p.tests.attn_res.model.harness import SUBTORUS_4X4_ENV; print(*(f'export {k}={v}' for k,v in SUBTORUS_4X4_ENV.items()), sep=chr(10))")"
for i in 1 2; do for mode in old new; do
  if [ $mode = old ]; then export MOE_HEAD_LOGITS_FIRST=0; else unset MOE_HEAD_LOGITS_FIRST; fi
  scripts/run_safe_pytest.sh --run-all models/demos/deepseek_v3_d_p/tests/perf/test_moe_block_host_perf.py -k "kimi_k3-xy4" -s > $D/host_${mode}_$i.log 2>&1
  echo "$mode $i rc=$?"; grep -aE "MoE block (traced|untraced)" $D/host_${mode}_$i.log | sed -E 's/-packed[^ ]*//; s/; target.*//'
done; done; echo DONE
