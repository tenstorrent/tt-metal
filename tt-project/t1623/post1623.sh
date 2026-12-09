#!/bin/bash
# post1623.sh <chain rc file>: the CPU-only reads of task 1623, after the fp32 dump chain (chain1623b.sh ffB) ends.
# Started detached: ttp detach post1623 --idle-ok "waits on chain1623b, then a CPU compare" -- bash tt-project/t1623/post1623.sh <rc>
# 1. waits for the chain's rc file (ttp detach --check)
# 2. the T1608 lines of the job's log                         -> ffB-lines.txt
# 3. hidden-in.pt, noise.pt, entry.pt of the arm against the base arm's (same input?) -> same-input.txt
# 4. per-block table, CPU float32 against the arm's dump      -> blocks-table.md, blocks-rows.json, cmp1623.log
# 5. the arm beside the base arm, with the pass-line verdict   -> ffB-vs-base.md
# Each CPU step runs through fasth3-cpu (nice 19, one process at a time, 8 threads on blx04's CPUs 16-23).
RC=${1:?chain rc file}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1623; B=/home/smarton/fasth3/data/t1577; Q=/home/smarton/fasth3/data/t1623
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
A=$Q/dev/flashofp32ffrefp; BASE=$B/dev/flashorefp
now() { TZ=America/Toronto date '+%H:%M %Z'; }
say() { echo "$(now) $*" | tee -a $D/post1623.log; }
until $P/harness/bin/ttp detach --check "$RC" > /dev/null 2>&1; do sleep 20; done
say "chain rc: $(cat "$RC" 2>/dev/null | head -1); load $(cut -d' ' -f1-3 /proc/loadavg)"
{ grep -ah "T1608 \|T1623 \|T1577 dump\|T1577 stop\|FIRST ERROR LINE" $A/run.log 2>/dev/null | cut -c1-1200 | tail -40; } > $D/ffB-lines.txt
say "T1608 lines: $(wc -l < $D/ffB-lines.txt)"
$PY - $A/blocks/meta.json <<'EOF' >> $D/post1623.log 2>&1
import json, sys
try:
    m = json.load(open(sys.argv[1]))
    print("meta complete:", m.get("complete"), "t1608:", json.dumps(m.get("t1608"))[:1500])
except Exception as e:
    print("meta: not readable:", e)
EOF
$PY - $A/blocks/meta.json > $D/ffB-census.txt 2>&1 <<'EOF2'
import json, sys
m = json.load(open(sys.argv[1]))
for job, t in sorted((m.get("t1623_jobs") or {}).items()):
    print(f"job {job}: ff_fp32 {t.get('ff_fp32')}, wrapped {len(t.get('wrapped') or [])}, absent {t.get('absent')}")
    c = t.get("census") or {}
    on = sum(v for k, v in c.items() if "fp32=True" in k); off = sum(v for k, v in c.items() if "fp32=False" in k)
    print(f"  calls with a config: fp32 on {on}, fp32 off {off}, other {sum(c.values()) - on - off}; distinct call sites {len(c)}")
    for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6d}  {k}")
    print("  forced:", json.dumps(t.get("forced"))[:3000])
    print("  refused:", json.dumps(t.get("refused"))[:3000])
EOF2
say "census: $(head -3 $D/ffB-census.txt | tr '\n' ';' | cut -c1-400)"
grep -q '"complete": true' $A/blocks/meta.json 2>/dev/null || { say "the arm's dump is not complete: no compare"; exit 3; }
export FASTH3_CPU_THREAD_CAP=8
$CPU $PY - $A/blocks $BASE/blocks > $D/same-input.txt 2>&1 <<'EOF'
import sys, torch
a, b = sys.argv[1], sys.argv[2]
def flat(x):
    if torch.is_tensor(x):
        return [x]
    if isinstance(x, dict):
        return [t for k in sorted(x, key=str) for t in flat(x[k])]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in flat(v)]
    return []
for name in ("noise.pt", "hidden-in.pt", "entry.pt"):
    try:
        ta, tb = flat(torch.load(f"{a}/{name}", map_location="cpu")), flat(torch.load(f"{b}/{name}", map_location="cpu"))
        eq = len(ta) == len(tb) and all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(ta, tb))
        md = max((float((x.float() - y.float()).abs().max()) for x, y in zip(ta, tb) if x.shape == y.shape), default=float("nan"))
        print(f"{name}: {len(ta)} tensors, bit-equal to the base arm's: {eq}, max abs diff {md:.3g}")
    except Exception as e:
        print(f"{name}: could not compare: {e}")
EOF
say "same-input: $(tr '\n' ';' < $D/same-input.txt | cut -c1-400)"
$CPU $PY $P/t1577/cmp1577.py --cpu $B/f32-f0 --dev $A --out $D/blocks-table.md --json $D/blocks-rows.json > $D/cmp1623.log 2>&1
say "cmp1577.py rc $?"
python3 $P/t1608/table1608.py $P/t1577/blocks-rows.json $D/blocks-rows.json $A/blocks/meta.json > $D/ffB-vs-base.md 2>> $D/post1623.log
say "table rc $?: $(tail -1 $D/ffB-vs-base.md)"
$P/harness/bin/ttp progress report result --key ffB-f0 "task 1623 per-block read of the fp32 arm: $(tail -1 $D/ffB-vs-base.md) (tt-project/t1623/ffB-vs-base.md)" > /dev/null 2>&1
say "post1623 done"
