"""opmap.py <op_id> [<op_id> ...] -> per-op logical maps (ns) from prof/.logs/profile_log_device.csv: the op's kernel
start corrected by the probe's clock offsets (start - theta, relative to the op's earliest corrected start), the
apparent (raw) start, and each core's own-clock duration. Needs results/physmap.json + results/skew_map.json."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
pm = json.loads((HERE / "results" / "physmap.json").read_text())
p2l = {
    (px, py): (pm["phys_x_by_logical_x"].index(px), pm["phys_y_by_logical_y"].index(py))
    for px in pm["phys_x_by_logical_x"]
    for py in pm["phys_y_by_logical_y"]
}
sm = json.loads((HERE / "results" / "skew_map.json").read_text())
theta = {tuple(map(int, k.split(","))): v for k, v in sm["theta"].items()}
f = open(HERE / "prof" / ".logs" / "profile_log_device.csv")
freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rd = csv.reader(f)
next(rd)
want = set(map(int, sys.argv[1:]))
st, en = defaultdict(dict), defaultdict(dict)
for r in rd:
    op = int(r[7])
    if op not in want or not r[10].strip().endswith("-KERNEL"):
        continue
    c = (int(r[1]), int(r[2]))
    if c not in p2l:
        continue
    c = p2l[c]
    t = int(r[5])
    if r[11].strip() == "ZONE_START":
        st[op][c] = min(st[op].get(c, t), t)
    else:
        en[op][c] = max(en[op].get(c, 0), t)
k = 1000 / freq
for op in sorted(want):
    cs = {c: s - theta[c] for c, s in st[op].items()}
    m = min(cs.values())
    a0 = min(st[op].values())
    for title, val in (
        ("corrected start", lambda c: (cs[c] - m) * k),
        ("apparent start", lambda c: (st[op][c] - a0) * k),
        ("own-clock duration", lambda c: (en[op][c] - st[op][c]) * k),
        ("corrected end", lambda c: (en[op][c] - theta[c] - m) * k),
    ):
        print(f"op {op} {title} (ns)")
        for y in range(10):
            print(f"y{y} " + " ".join(f"{val((x, y)):6.0f}" if (x, y) in st[op] else "     ." for x in range(11)))
