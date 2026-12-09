#!/bin/bash
# usage: ds41_knobs.sh "ENV=.. ENV=.." ... -> one line per config: us for 2K/8K/16K uniform + 8K/16K zipf
D=ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert
cd "$(dirname "$0")/../../../../../../.."
for cfg in "$@"; do
  L=knob_tmp.log
  env $cfg DS_CHUNKS=2048,8192,16384 PYTHONPATH=$D:. timeout 900 scripts/run_safe_pytest.sh --run-all $D/ds41_util.py -q > $L 2>&1
  python3 - "$cfg" $L <<'PY'
import re,sys
v={}
for l in open(sys.argv[2],errors='ignore'):
    m=re.search(r'chunk (\d+) (\w+) base: ([\d.]+) us',l)
    if m: v[(int(m[1]),m[2])]=float(m[3])
ks=[(2048,'uniform'),(8192,'uniform'),(16384,'uniform'),(8192,'zipf'),(16384,'zipf')]
print("%-34s"%(sys.argv[1] or "base"), "  ".join("%7.1f"%v[k] if k in v else "   FAIL" for k in ks), flush=True)
PY
done
