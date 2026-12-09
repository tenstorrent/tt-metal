#!/bin/bash
# usage: run_with_shim.sh <ids file> <tag> [timeout s]
# Runs ttnn's own unit tests (ids from the r19 trace) with the group-6 shim switching ttnn.reshape to gen_reshape
# (G6_SHIM_OPS=reshape), native fallback off, values verified against native (G6_SHIM_VERIFY) and specs compared
# (G6_SHIM_SPECCHECK, written to the trace). Output: generated/gen_reshape_ttnn_tests/<tag>.{jsonl,json,trace,out}
set -u
IDS=$1; TAG=$2; TO=${3:-7200}
S=$(cd "$(dirname "$0")/../../../../.." && pwd)
SHIM=/localdev/pmilojevic/e2e/shim
OUT=$S/generated/gen_reshape_ttnn_tests; mkdir -p $OUT
cd $S; source python_env/bin/activate
export TT_METAL_HOME=$S PYTHONPATH=$SHIM:$S/ttnn:$S:$S/tools TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="10,9"
export G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_OPS=reshape G6_SHIM_VERIFY=1 G6_SHIM_VERIFY_MAX=${VERIFY_MAX:-1} G6_SHIM_SPECCHECK=1
export G6_SHIM_TRACE=$OUT/$TAG.trace G6_TESTS_OUT=$OUT/$TAG.jsonl G6_SHIM_STATS=$OUT/$TAG.json
rm -f $OUT/$TAG.jsonl $OUT/$TAG.trace
.claude/skills/tooling/scripts/chip_run.sh 0 shim_$TAG -t $TO -- python /localdev/pmilojevic/ttnn_tests/run_ids.py $IDS > $OUT/$TAG.out 2>&1
tail -3 $OUT/$TAG.out
python3 - <<PY
import json,collections
c=collections.Counter(); fails=[]
for l in open("$OUT/$TAG.jsonl"):
    r=json.loads(l); c[r["outcome"]]+=1
    if r["outcome"]!="passed": fails.append((r["id"], r.get("err","")[:160]))
d=json.load(open("$OUT/$TAG.json"))
print("outcomes", dict(c), "stats", d["stats"].get("reshape"))
for k,v in d["refusals"].get("reshape",{}).items(): print("REFUSED %3d %s"%(v,k[:200]))
for m in d["mismatches"]: print("MISMATCH", m)
for f in fails: print("FAIL", f)
spec=[l for l in open("$OUT/$TAG.trace") if l.startswith("SPEC")]
print(len(spec), "spec diffs"); [print(" ", s[:400].rstrip()) for s in spec[:40]]
PY
