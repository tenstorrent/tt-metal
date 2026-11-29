"""Gate / up x / W waits by (chunk, shard, pass), slowest chip, median over cores: python3 spw.py CSV"""
import csv, collections, statistics as st, sys

f = open(sys.argv[1])
next(f)
C = collections.defaultdict(list)  # core -> [(kind, sp, a, b)]
for r in csv.DictReader(f, skipinitialspace=True):
    if r["RISC processor type"] != "TRISC_0" or r["zone name"] not in ("SE-SPW", "SE-SPT"):
        continue
    d = int(r["data"])
    C[(r["PCIe slot"], r["core_x"], r["core_y"])].append(
        (r["zone name"], d >> 24, (d >> 12) & 4095, d & 4095, d & 0xFFFFFF)
    )
chips = collections.defaultdict(list)
for k in C:
    chips[k[0]].append(k)
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for chip, cores in chips.items():
    for k in cores:
        seen = collections.Counter()
        for z, sp, a, b, t in C[k]:
            chunk = seen[(z, sp)]
            seen[(z, sp)] += 1
            key = (chunk, sp >> 4, sp & 15)
            if z == "SE-SPW":
                agg[chip][key + ("xw",)].append(a * 16 / 1350)
                agg[chip][key + ("ww",)].append(b * 16 / 1350)
            else:
                agg[chip][key + ("span",)].append(t * 16 / 1350)
# slowest chip = largest total span median
chip = max(agg, key=lambda c: sum(st.median(v) for k, v in agg[c].items() if k[3] == "span"))
a = agg[chip]
keys = sorted({k[:3] for k in a})
print(f"chip {chip}: chunk shard pass | span xw ww (us, median over {len(chips[chip])} cores)")
tot = collections.defaultdict(float)
for k in keys:
    if not all(a.get(k + (m,)) for m in ("span", "xw", "ww")):
        continue
    s, x, w = (st.median(a[k + (m,)]) for m in ("span", "xw", "ww"))
    tot[(k[0], "span")] += s
    tot[(k[0], "xw")] += x
    tot[(k[0], "ww")] += w
    print(f"  {k[0]} {k[1]} {k[2]} | {s:6.1f} {x:6.1f} {w:5.1f}")
for c in sorted({k[0] for k in keys}):
    print(f"chunk {c}: span {tot[(c,'span')]:.0f} xw {tot[(c,'xw')]:.0f} ww {tot[(c,'ww')]:.0f}")
