import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
headruns = set()
for r in rd:
    if (
        r["zone name"] in ("SE-GUXW", "SE-GUWW", "SE-GUPW")
        or r["zone name"] == "SE-GU"
        or r["zone name"].endswith("-KERNEL")
    ):
        rows[r["run host ID"]].append(r)
    if r["zone name"] == "SE-GU":
        headruns.add(r["run host ID"])
run = max(headruns, key=int)
R = rows[run]
for risc in ("TRISC_0", "TRISC_1", "TRISC_2"):
    per = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in R:
        if r["RISC processor type"] == risc and r["zone name"] in ("SE-GUXW", "SE-GUWW", "SE-GUPW"):
            per[r["zone name"]][(r["PCIe slot"], r["core_x"], r["core_y"])] += int(r["data"]) / M
    if per:
        print(
            risc,
            " | ".join(
                f"{z}: med {st.median(v.values()):6.1f} max {max(v.values()):6.1f} min {min(v.values()):6.1f} us"
                for z, v in sorted(per.items())
            ),
        )
