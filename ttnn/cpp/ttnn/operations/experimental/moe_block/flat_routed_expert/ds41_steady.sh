#!/bin/bash
# usage: ds41_steady.sh "ENV=.." ... -> steady us/expert at 64/128/256 rows (4x4 vs 2x4 stages)
D=ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert
cd "$(dirname "$0")/../../../../../../.."
for cfg in "$@"; do
  env $cfg DS_STEADY=1 DS_VARIANTS="${DSV:-base:pin=1}" DS_ROWS=64,128,256 PYTHONPATH=$D:. timeout 900 scripts/run_safe_pytest.sh --run-all $D/ds41_util.py -q > st_tmp.log 2>&1
  python3 - "$cfg" <<'P'
import re,sys
s={}
for l in open('st_tmp.log',errors='ignore'):
    m=re.search(r'STEADY epc (\d+) rows (\d+): ([\d.]+)',l)
    if m: s[(int(m[1]),int(m[2]))]=float(m[3])
print("%-60s"%(sys.argv[1] or "base"), "  ".join("%6.2f"%((s[(48,r)]-s[(24,r)])/24) if (48,r) in s and (24,r) in s else "  FAIL" for r in (64,128,256)), flush=True)
P
done
