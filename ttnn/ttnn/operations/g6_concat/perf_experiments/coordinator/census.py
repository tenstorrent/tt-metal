# Host-only plan census of every A/B scenario (110 cores, row-wise split), joined with A/B ns.
import json, math, sys

d = json.load(open("generated/meta/g6_concat/evidence/ab.json"))
rows = d["rows"]
NC = 110


def ct(x):
    return (x + 31) // 32


out = []
for r in rows:
    i = r["input"]
    shapes = i["shapes"]
    rank = len(shapes[0])
    dd = i["dim"] % rank
    o = r["output_measured"]["new"]["out_shape"]
    dt = i["dtype"]
    lay = i["layout"]
    esz = {"BFLOAT16": 2, "FLOAT32": 4, "BFLOAT8_B": 1.0625}[dt]
    if lay == "ROW_MAJOR":
        pages = math.prod(o[:-1])
        pb = int(o[-1] * esz)
    else:
        pages = math.prod(o[:-2]) * ct(o[-2]) * ct(o[-1])
        pb = int(1024 * esz)
    regime = "rm" if lay == "ROW_MAJOR" else "tile"
    if lay != "ROW_MAJOR" and dd == rank - 2:
        off = 0
        for s in shapes[:-1]:
            off += s[dd]
            if off % 32:
                regime = "gather"
                break
    nc = min(pages, NC)
    g1 = math.ceil(pages / nc)
    bp = min(g1, max(1, 131072 // pb))
    nb = math.ceil(g1 / bp)
    out.append(
        dict(
            name=f"{r['model']} {r['idx']}",
            sp=r["speedup"],
            stock=r["stock_us"] * 1000,
            new=r["new_us"] * 1000,
            dt=dt,
            lay=lay,
            reg=regime,
            dim=dd,
            rank=rank,
            pages=pages,
            pb=pb,
            cores=nc,
            ppc=g1,
            bp=bp,
            nb=nb,
            inb="/".join(sorted(set(i["buffers"]))),
            outb=r["output"]["memory"].split("/")[-1],
            K=len(shapes),
        )
    )
json.dump(out, open("generated/meta/g6_concat/perf1/census.json", "w"), indent=0)
key = sys.argv[1] if len(sys.argv) > 1 else "sp"
for c in sorted(out, key=lambda c: c[key]):
    print(
        f"{c['name']:12s} sp {c['sp']:.3f} st {c['stock']:9.0f} new {c['new']:9.0f} {c['dt'][:4]} {c['lay'][:3]} {c['reg']:6s} d{c['dim']} K{c['K']:2d} pg {c['pages']:6d} pb {c['pb']:5d} cores {c['cores']:3d} ppc {c['ppc']:4d} bp {c['bp']:3d} nb {c['nb']:3d} {c['inb']}->{c['outb']}"
    )
