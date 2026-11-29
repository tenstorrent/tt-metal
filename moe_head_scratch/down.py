"""Down + reduce-scatter (chunk 0) per core on TRISC_0: down passes (SE-DP), finishes (SE-FN) and their arrival waits (SE-FW)."""
import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
Z = ("SE-DP", "SE-FN", "SE-FW", "SE-DOWNRS")
for r in rd:
    z = r["zone name"]
    if (z in Z and r["RISC processor type"] == "TRISC_0") or z.endswith("-KERNEL"):
        rows[r["run host ID"]].append(r)
run = max((k for k, v in rows.items() if any(r["zone name"] == "SE-DP" for r in v)), key=int)
R = rows[run]
chip = R[0]["PCIe slot"]
t0 = min(int(r["time[cycles since reset]"]) for r in R if r["zone name"].endswith("-KERNEL") and r["PCIe slot"] == chip)
iv = collections.defaultdict(list)
op = {}
for r in sorted(
    (r for r in R if r["PCIe slot"] == chip and r["zone name"] in Z), key=lambda r: int(r["time[cycles since reset]"])
):
    k = (int(r["core_x"]), int(r["core_y"]), r["zone name"])
    t = int(r["time[cycles since reset]"])
    if r["type"] == "ZONE_START":
        op[k] = t
    elif k in op:
        iv[k].append(((op.pop(k) - t0) / M, (t - t0) / M))
cores = sorted({(x, y) for x, y, z in iv if z == "SE-DP"})


def tot(c, z):
    return sum(b - a for a, b in iv[(c[0], c[1], z)])


print(
    f"chip {chip}: per core sums (median / max over {len(cores)} cores): DOWNRS {st.median(tot(c,'SE-DOWNRS') for c in cores):.1f}/{max(tot(c,'SE-DOWNRS') for c in cores):.1f}  "
    f"down passes {st.median(tot(c,'SE-DP') for c in cores):.1f}/{max(tot(c,'SE-DP') for c in cores):.1f} (n {st.median(len(iv[(c[0],c[1],'SE-DP')]) for c in cores)})  "
    f"finishes {st.median(tot(c,'SE-FN') for c in cores):.1f}/{max(tot(c,'SE-FN') for c in cores):.1f} (n {st.median(len(iv[(c[0],c[1],'SE-FN')]) for c in cores)})  "
    f"of which arrival waits {st.median(tot(c,'SE-FW') for c in cores):.1f}/{max(tot(c,'SE-FW') for c in cores):.1f}"
)
# timeline of one median core and the slowest core
for c in (cores[len(cores) // 2], max(cores, key=lambda c: iv[(c[0], c[1], "SE-DOWNRS")][0][1])):
    ev = sorted([(a, b, z) for z in ("SE-DP", "SE-FN", "SE-FW") for a, b in iv[(c[0], c[1], z)]])
    print(f"core {c}: " + " ".join(f"{z[3:]}{a:.0f}-{b:.0f}" for a, b, z in ev))
