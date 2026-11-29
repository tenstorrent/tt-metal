"""Gate / up cycles a tile multiply by column pass widths: python3 gu_rate.py CSV LOG K_TILES [ROW_TILES]"""
import csv, collections, statistics as st, sys, re, ast

csv_path, log, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
rtpc = int(sys.argv[4]) if len(sys.argv) > 4 else 2
line = [l for l in open(log, errors="ignore") if "L1DUMP pairs" in l][-1]
gate_up = ast.literal_eval(re.search(r"gate_up (\[\[.*?\]\]) down", line).group(1))
f = open(csv_path)
next(f)
C = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(f, skipinitialspace=True):
    if r["RISC processor type"] != "TRISC_0":
        continue
    z, k = r["zone name"], (r["PCIe slot"], int(r["core_x"]), int(r["core_y"]))
    if z == "SE-GU":
        C[k][r["type"]].append(int(r["time[cycles since reset]"]))
    elif z in ("SE-GUXW", "SE-GUWW"):
        C[k][z].append(int(r["data"]))
xs = collections.defaultdict(set)
for k, v in C.items():
    if v["ZONE_START"]:
        xs[k[0]].add(k[1])
col = {(c, x): i for c, s in xs.items() for i, x in enumerate(sorted(s))}
by = collections.defaultdict(list)
for k, v in C.items():
    if not v["ZONE_START"]:
        continue
    n = len(v["ZONE_START"])
    busy = sum(e - s for s, e in zip(v["ZONE_START"], v["ZONE_END"])) - sum(v["SE-GUXW"]) - sum(v["SE-GUWW"])
    w = gate_up[col[(k[0], k[1])]]
    by[str(w)].append(busy / (n * rtpc * K * sum(w)))
print({w: round(st.median(v), 1) for w, v in sorted(by.items())})
