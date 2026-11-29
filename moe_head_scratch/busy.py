import csv, sys, collections, statistics as st

f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
R = [r for r in rd if r["zone name"] in ("SE-GUXW", "SE-GUWW", "SE-GU") and r["RISC processor type"] == "TRISC_0"]
run = max(int(r["run host ID"]) for r in R)
R = [r for r in R if int(r["run host ID"]) == run]
d = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    k = (r["PCIe slot"], int(r["core_x"]), int(r["core_y"]))
    d[k][r["zone name"] + r["type"]].append(
        int(r["data"]) if r["zone name"] != "SE-GU" else int(r["time[cycles since reset]"])
    )
for meas in ["busy", "xw", "ww", "span"]:
    bycol = collections.defaultdict(list)
    for k, v in d.items():
        for c in range(len(v["SE-GUZONE_END"])):
            span = (v["SE-GUZONE_END"][c] - v["SE-GUZONE_START"][c]) / 1350
            xw = v["SE-GUXWTS_DATA"][c] / 1350
            ww = v["SE-GUWWTS_DATA"][c] / 1350
            bycol[(k[1], c)].append({"busy": span - xw - ww, "xw": xw, "ww": ww, "span": span}[meas])
    print(meas, {c: round(st.median(v), 1) for c, v in sorted(bycol.items())})
