# FastH3 t767: compact view of a `prof` run: slots x cases (mean/max ms, mean count) and compute cores bucketed by step count.
# usage: python percore767.py <out dir> [bucket width in steps, default 50]
import json, pickle, os, sys, statistics as st
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reduce767 as R

out = sys.argv[1]
bw = int(sys.argv[2]) if len(sys.argv) > 2 else 50
pk = f"{out}/runs.pkl"
if os.path.exists(pk):
    freq, runs = pickle.load(open(pk, "rb"))
else:
    freq, runs = R.load(f"{out}/profile_log_device.csv")
    pickle.dump((freq, runs), open(pk, "wb"))
ms = lambda c: c / (freq * 1e3)
cases = [json.loads(l)["case"] for l in open(f"{out}/prof_order.jsonl") if l.strip()]
per = max(len(l) for l in runs.values()) // len(cases)
print("cases", cases, "per", per)
for l in open(f"{out}/results.jsonl"):
    d = json.loads(l)
    print("  op", d.get("case"), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k in ("traced_ms", "density", "op_ms")})
def sel(ci, trisc):
    return {k: l[ci * per + per - 1] for k, l in runs.items() if (("TRISC" in k[3]) == trisc) and len(l) > ci * per + per - 1}
for trisc, names in ((False, R.READER), (True, R.COMPUTE)):
    S = [sel(ci, trisc) for ci in range(len(cases))]
    print("\n" + ("COMPUTE" if trisc else "READER") + "  mean/max ms (count) per case")
    print(f"  {'kernel':<24}" + "".join(f"{st.mean(ms(r['kern']) for r in s.values()):8.3f}/{max(ms(r['kern']) for r in s.values()):6.3f}{'':8}" for s in S))
    for sl, nm in names.items():
        row = f"  {nm:<24}"
        for s in S:
            v = [ms(r["slots"].get(sl, (0, 0))[1]) for r in s.values()]
            c = st.mean(r["slots"].get(sl, (0, 0))[0] for r in s.values())
            row += f"{st.mean(v):8.3f}/{max(v):6.3f}({c:6.1f})"
        print(row)
    for i in (0, 7):
        row = f"  iter{i} start->end mean  "
        for s in S:
            a = [ms(r["slots"][i][1]) for r in s.values() if r["slots"].get(i, (0, 0))[0]]
            b = [ms(r["slots"][8 + i][1]) for r in s.values() if r["slots"].get(8 + i, (0, 0))[0]]
            row += f"{(st.mean(a) if a else 0):7.3f}->{(st.mean(b) if b else 0):7.3f}(mx{(max(b) if b else 0):6.3f}) "
        print(row)
for ci, case in enumerate(cases):
    s = sel(ci, True)
    b = defaultdict(list)
    for k, r in s.items():
        sl = r["slots"]
        e7 = ms(sl[15][1]) if sl.get(15, (0, 0))[0] else 0
        b[sl.get(19, (0, 0))[0] // bw * bw].append((ms(r["kern"]), ms(sl.get(19, (0, 0))[1]), ms(sl.get(32, (0, 0))[1]), ms(sl.get(16, (0, 0))[1]), ms(sl.get(17, (0, 0))[1]), e7))
    print(f"\n{case}: steps bucket -> cores, kern mean/max, run_step mean/max, tables, plan wait, pop_kv, pass1 end mean/max")
    for key in sorted(b):
        v = b[key]
        col = lambda j: [x[j] for x in v]
        print(f"  {key:5d} {len(v):5d}  {st.mean(col(0)):.3f}/{max(col(0)):.3f}  {st.mean(col(1)):.3f}/{max(col(1)):.3f}  {st.mean(col(2)):.3f}  {st.mean(col(3)):.3f}  {st.mean(col(4)):.3f}  {st.mean(col(5)):.3f}/{max(col(5)):.3f}")
