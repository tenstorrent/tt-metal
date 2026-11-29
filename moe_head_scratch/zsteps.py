"""Gate/up steps (chunk 0) from SE-WX / SE-WW zones on TRISC_0: per step index, median start, x wait, W wait, step period."""
import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
for r in rd:
    z = r["zone name"]
    if (z in ("SE-WX", "SE-WW", "SE-GU") and r["RISC processor type"] == "TRISC_0") or z.endswith("-KERNEL"):
        rows[r["run host ID"]].append(r)
run = max((k for k, v in rows.items() if any(r["zone name"] == "SE-WX" for r in v)), key=int)
R = rows[run]
chip = R[0]["PCIe slot"]
t0 = min(int(r["time[cycles since reset]"]) for r in R if r["zone name"].endswith("-KERNEL") and r["PCIe slot"] == chip)
iv = collections.defaultdict(list)
op = {}
for r in sorted(
    (r for r in R if r["PCIe slot"] == chip and r["zone name"] in ("SE-WX", "SE-WW", "SE-GU")),
    key=lambda r: int(r["time[cycles since reset]"]),
):
    k = (r["core_x"], r["core_y"], r["zone name"])
    t = int(r["time[cycles since reset]"])
    if r["type"] == "ZONE_START":
        op[k] = t
    elif k in op:
        iv[k].append(((op.pop(k) - t0) / M, (t - t0) / M))
cores = {(x, y) for x, y, z in iv if z == "SE-WX"}
n = min(len(iv[(x, y, "SE-WX")]) for x, y in cores)
print(
    f"chip {chip}, {len(cores)} cores, {n} steps recorded (min over cores); GU chunk 0 med {st.median(iv[(x,y,'SE-GU')][0][0] for x,y in cores):.1f}..{st.median(iv[(x,y,'SE-GU')][0][1] for x,y in cores):.1f}"
)
tx = tw = 0
for i in range(n):
    s = [iv[(x, y, "SE-WX")][i][0] for x, y in cores]
    xw = [iv[(x, y, "SE-WX")][i][1] - iv[(x, y, "SE-WX")][i][0] for x, y in cores]
    ww = [iv[(x, y, "SE-WW")][i][1] - iv[(x, y, "SE-WW")][i][0] for x, y in cores if len(iv[(x, y, "SE-WW")]) > i]
    per = [iv[(x, y, "SE-WX")][i + 1][0] - iv[(x, y, "SE-WX")][i][0] for x, y in cores] if i + 1 < n else [0]
    tx += st.median(xw)
    tw += st.median(ww) if ww else 0
    print(
        f"{i:3d} start {st.median(s):6.1f} | x {st.median(xw):5.2f} (max {max(xw):5.2f}) | W {st.median(ww) if ww else 0:5.2f} (max {max(ww) if ww else 0:5.2f}) | period {st.median(per):5.2f}"
    )
print(f"sum of median waits: x {tx:.1f}  W {tw:.1f}")
