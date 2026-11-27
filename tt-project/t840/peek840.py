# peek840.py <reduced.json>: slots x cases (mean over chips of the per-chip core mean), then per-chip lines of one case
import json, sys, statistics as st
from reduce840 import NAMES
d = json.load(open(sys.argv[1]))["cases"]
cases = list(d)
print(" " * 44 + "".join(f"{c.split('/')[-1][-14:]:>15}" for c in cases))
for kind in ("compute", "reader", "g_reader0", "g_reader1", "g_writer0", "g_writer1", "writer", "balance", "dreader", "dcompute", "dwriter", "unmarked"):
    if not any(kind in ch for c in cases for ch in d[c].values()):
        continue
    def row(name, f):
        v = []
        for c in cases:
            xs = [f(ch[kind]) for ch in d[c].values() if kind in ch]
            v.append(f"{st.mean(xs):>15.3f}" if xs else " " * 15)
        print(f"{kind[:9]:<10}{name:<34}" + "".join(v))
    row("cores", lambda x: x["cores"]); row("kernel mean", lambda x: x["life"][0]); row("kernel max on chip", lambda x: x["life"][1])
    for s, name in NAMES.get(kind, {}).items():
        row(name[:33], lambda x: x["slot"].get(str(s), [0, 0, 0])[0])
        if kind.startswith("g_") or s in (16,):
            row("   count", lambda x: x["slot"].get(str(s), [0, 0, 0])[2])
    for nm in ("start", "end"):
        for i in range(16):
            row(f"{nm} {i}", lambda x: next((m[1] for m in x[nm] if m[0] == i), float("nan")))
if len(sys.argv) > 2:
    c = next(c for c in cases if sys.argv[2] in c)
    print(f"\nper chip, {c}: chip | compute life mean max | reader life mean max | ring sync wait mean max count | pass-1 end | plan wait | pop_kv | KQ wait | credit | consumer")
    for dev, ch in sorted(d[c].items(), key=lambda kv: int(kv[0])):
        co, re = ch.get("compute"), ch.get("reader")
        if not co or not re: continue
        g = lambda x, s, i=0: x["slot"].get(str(s), [0, 0, 0])[i]
        e7 = next((m[1] for m in re["end"] if m[0] == 7), float("nan"))
        print(f"{int(dev):>3} | {co['life'][0]:6.3f} {co['life'][1]:6.3f} | {re['life'][0]:6.3f} {re['life'][1]:6.3f} | {g(re,16):6.3f} {g(re,16,1):6.3f} {g(re,16,2):5.1f} | {e7:6.3f} | {g(co,16):6.3f} | {g(co,17):6.3f} | {g(co,20):6.3f} | {g(re,24):6.3f} | {g(re,26):6.3f}")
