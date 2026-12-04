# corrected.py <sweep.tsv> : for every row (label ... csv in the last column), the profiled duration
# (max end - min start over cores, cycles, median of launches 2..) and the duration with each core's
# timer offset removed (timer_offsets_h0.json and _h9.json, the two bounds of the multicast-latency
# model). Prints ns at 1.35 GHz: label  profiled  wall_h0  wall_h9  profiled_skew  true_skew_h0  true_skew_h9
import csv, json, os, statistics, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OFF = {
    h: {tuple(map(int, k.split(","))): v for k, v in json.load(open(f"{HERE}/timer_offsets_h{h}.json")).items()}
    for h in (0, 9)
}


def durs(path):
    rows = list(csv.reader(open(path)))[2:]
    st = defaultdict(lambda: defaultdict(list))
    en = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r[10].endswith("-KERNEL"):
            (st if r[11] == "ZONE_START" else en)[int(r[7])][(int(r[1]), int(r[2]))].append(int(r[5]))
    out = defaultdict(list)
    for run in sorted(st)[1:]:
        s = {c: min(v) for c, v in st[run].items()}
        e = {c: max(v) for c, v in en[run].items()}
        out["prof"].append(max(e.values()) - min(s.values()))
        out["pskew"].append(max(s.values()) - min(s.values()))
        for h, off in OFF.items():
            out[f"w{h}"].append(max(e[c] - off[c] for c in e) - min(s[c] - off[c] for c in s))
            out[f"sk{h}"].append(max(s[c] - off[c] for c in s) - min(s[c] - off[c] for c in s))
    return {k: statistics.median(v) for k, v in out.items()}


print("label\tprofiled_ns\twall_h0_ns\twall_h9_ns\tprof_skew_cyc\ttrue_skew_h0\ttrue_skew_h9")
for line in open(sys.argv[1]):
    f = line.rstrip("\n").split("\t")
    if len(f) < 3 or not f[-1].endswith(".csv"):
        continue
    d = durs(os.path.join(os.path.dirname(f[-1]), "profile_log_device.csv"))
    ns = lambda c: f"{c / 1.35:.0f}"
    print(f"{f[0]}\t{ns(d['prof'])}\t{ns(d['w0'])}\t{ns(d['w9'])}\t{d['pskew']:.0f}\t{d['sk0']:.0f}\t{d['sk9']:.0f}")
