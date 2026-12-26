"""First-piece timing on each chip from profile_log_device.csv (last run): per-core end of the first c_mm / rd_mm,
port stage wait end. usage: python3 first_zones.py [csv]"""
import csv, sys, collections, statistics as st

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
rows = []
with open(path) as f:
    next(f)
    r = csv.reader(f)
    hdr = [h.strip() for h in next(r)]
    rows = list(r)
I = {h: i for i, h in enumerate(hdr)}
runs = collections.defaultdict(set)
for x in rows:
    runs[int(x[I["PCIe slot"]])].add(int(x[I["run host ID"]]))
F = 1350.0
for dev in sorted(runs):
    last = max(runs[dev])
    ev = [x for x in rows if int(x[I["PCIe slot"]]) == dev and int(x[I["run host ID"]]) == last]
    open_, z = {}, collections.defaultdict(list)
    for x in ev:
        key = (int(x[I["core_x"]]), int(x[I["core_y"]]), x[I["RISC processor type"]], x[I["zone name"]])
        t = int(x[I["time[cycles since reset]"]])
        if x[I["type"]] == "ZONE_START":
            open_.setdefault(key, []).append(t)
        elif x[I["type"]] == "ZONE_END" and open_.get(key):
            s = open_[key].pop()
            z[key].append((s, t))
    t0 = min(s for k, v in z.items() if k[3].endswith("-KERNEL") for s, _ in v)

    def firsts(name):
        out = {}
        for k, v in z.items():
            if k[3] == name:
                v = sorted(v)
                out[(k[0], k[1])] = v
        return out

    mm, rd = firsts("c_mm"), firsts("rd_mm")
    e1 = sorted(((v[0][1] - t0) / F, c) for c, v in mm.items())
    d1 = [(v[0][1] - v[0][0]) / F for v in mm.values()]
    d2 = [(v[1][1] - v[1][0]) / F for v in mm.values() if len(v) > 1]
    r1 = sorted(((v[0][1] - t0) / F, c) for c, v in rd.items())
    ps = firsts("ps_stage_wait")
    psw = [((v[0][1] - t0) / F, c) for c, v in ps.items()]
    print(
        f"== dev {dev}: first c_mm end min {e1[0][0]:.1f} med {st.median([e for e,_ in e1]):.1f} max {e1[-1][0]:.1f} (slowest {e1[-1][1]}); "
        f"first c_mm dur mean {st.mean(d1):.1f}, 2nd {st.mean(d2) if d2 else 0:.1f}; first rd_mm end max {r1[-1][0]:.1f} ({r1[-1][1]})"
    )
    for cc in [(0, 0), (1, 0), (2, 0), (0, 1), (5, 5)]:
        if cc in mm:
            print(
                f"   core {cc}: c_mm1 [{(mm[cc][0][0]-t0)/F:.1f},{(mm[cc][0][1]-t0)/F:.1f}] rd_mm1 end {(rd[cc][0][1]-t0)/F:.1f}"
            )
    print("   port first stage ready:", sorted((round(a, 1), c) for a, c in psw))
