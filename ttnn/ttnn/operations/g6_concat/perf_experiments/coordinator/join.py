import re, sys


def load_ab(path):
    d = {}
    for line in open(path):
        if line.startswith("#") or line.startswith("case\t"):
            continue
        f = line.rstrip("\n").split("\t")
        m, i = f[0].split()
        d[{"Qwen": "qw", "FLUX": "flux", "Panoptic": "pan"}[m] + i] = (f[0], float(f[3]), float(f[4]))
    return d


def load_runs(path, suffix):
    d = {}
    for line in open(path):
        f = line.split("\t")
        lab = f[0]
        m = re.search(r"median=([\d.]+)", line)
        if m and lab.endswith(suffix):
            d[lab[: -len(suffix)]] = float(m.group(1))
    return d


kind = sys.argv[1]
if kind == "guard":
    ab = load_ab("generated/meta/g6_concat/rounds/r01_guard_set.tsv")
    fin = load_runs(f"{sys.argv[2]}", "_gfin")
    rows = []
    for k, (name, st, old) in ab.items():
        n = fin.get(k)
        rows.append((n / st if n else 9, k, name, st, old, n))
    rows.sort(reverse=True)
    print("id name | stock(A/B) old(A/B) final | final/stock final/old")
    for r, k, name, st, old, n in rows:
        flag = ("NEAR" if r > 0.95 else "") + (" REG" if n and n / old > 1.03 else "")
        print(f"{k:7s} {name:12s} | {st:10.0f} {old:10.0f} {n or 0:10.0f} | {r:.3f} {n/old if n else 0:.3f} {flag}")
