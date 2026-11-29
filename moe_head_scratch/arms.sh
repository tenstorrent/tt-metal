#!/bin/bash
# Perf arms on the carve: each arm is "name:ENV1=1,ENV2=1" (or "name:" for none); 2 runs each; prints plan + moe_head.
cd "$(dirname "$0")/.."; source python_env/bin/activate
D=$1; K=$2; shift 2; T=models/demos/deepseek_v3_d_p/tests; mkdir -p $D
export TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=INFO; unset TT_METAL_ENV TT_METAL_DEVICE_PROFILER
eval "$(python3 -c "from models.demos.deepseek_v3_d_p.tests.attn_res.model.harness import SUBTORUS_4X4_ENV; print(*(f'export {k}={v}' for k,v in SUBTORUS_4X4_ENV.items()), sep=chr(10))")"
for i in 1 2; do for arm in "$@"; do
  name=${arm%%:*}; envs=${arm#*:}
  ( for e in ${envs//,/ }; do export $e; done
    scripts/run_safe_pytest.sh --run-all "$T/moe_block/test_moe_block_models.py::test_moe_block_perf" -k "$K" > $D/${name}_$i.log 2>&1
    echo "$name run $i rc=$?" )
  python3 - $D/${name}_$i.log <<'PY'
import re,sys
cur=None
for l in open(sys.argv[1],errors='ignore'):
    m=re.search(r'::test_\w+\[blackhole-([^\]]+)\]',l)
    if m: cur=re.sub(r'-\d+@.*','',m.group(1))
    if 'head engine' in l: print('  ',cur,'|',l.split('head engine ')[1].strip()[:150])
    if re.search(r'moe_head: (ok|faster|slow)',l): print('  ',l.strip().split('PERF ')[-1][:110])
PY
done; done; echo DONE
