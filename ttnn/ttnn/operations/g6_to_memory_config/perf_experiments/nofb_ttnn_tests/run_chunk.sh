#!/bin/bash
# usage: run_chunk.sh NN  — ttnn's own tests (ids_NN.txt) through the g6 shim, to_memory_config only, native fallback off.
set -u
S=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; E=/localdev/pmilojevic/e2e; T=/localdev/pmilojevic/ttnn_tests; O=$S/generated/nofb
cd $S; source python_env/bin/activate
export TT_METAL_HOME=$S PYTHONPATH=$E/shim:$S/ttnn:$S:$S/tools TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="10,9" G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_OPS=to_memory_config G6_TESTS_OUT=$O/v_$1.jsonl G6_SHIM_STATS=$O/v_$1.json
rm -f $O/v_$1.jsonl
.claude/skills/tooling/scripts/chip_run.sh 0 v_tmc_$1 -t ${2:-560} -- python $T/run_ids.py $O/ids_$1.txt > $O/v_$1.out 2>&1
python3 - "$O" "$1" <<'PY'
import json,collections,sys
O,n=sys.argv[1],sys.argv[2]
c=collections.Counter(); fails=[]
for l in open(f"{O}/v_{n}.jsonl"):
    r=json.loads(l); c[r["outcome"]]+=1
    if r["outcome"]=="failed": fails.append((r["id"], r.get("err","")[:200]))
try:
    d=json.load(open(f"{O}/v_{n}.json")); st=d["stats"].get("to_memory_config",{}); reasons=d["refusals"].get("to_memory_config",{})
except Exception as e:
    st={}; reasons={"stats unreadable": str(e)}
print("chunk", n, dict(c), "g6 calls", st.get("g6",0), "refused", st.get("fallback",0), "strict_refused", st.get("strict_refused",0))
for k,v in reasons.items(): print("  REFUSAL", v, k[:250])
for f in fails: print("  FAIL", f[0], "|", f[1])
PY
tail -1 $O/v_$1.out
