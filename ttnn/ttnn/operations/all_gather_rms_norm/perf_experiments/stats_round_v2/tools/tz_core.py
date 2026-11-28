"""per chip, every traced op call after the spin: per port core, start/end of selected zones (us from the call's first kernel start)"""
import collections, csv, sys

path = sys.argv[1]
Z = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ps_stats_send", "ps_far_ready", "pr_last_wait", "pr_last_mc"]
with open(path) as f:
    freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.DictReader((l.replace(", ", ",") for l in f)))
by = collections.defaultdict(list)
for r in rows:
    by[r["PCIe slot"]].append(r)
for dev, rs in sorted(by.items()):
    ks = sorted(
        int(r["time[cycles since reset]"])
        for r in rs
        if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
    )
    calls, cur = [], []
    for t in ks:
        if cur and t - cur[-1] > 3 * freq:
            calls.append(cur)
            cur = []
        cur.append(t)
    calls.append(cur)
    calls = [c for c in calls if len(c) > 20][-3:]
    st = {}
    ev = collections.defaultdict(list)
    for r in sorted(rs, key=lambda r: int(r["time[cycles since reset]"])):
        k = (r["core_x"], r["core_y"], r["RISC processor type"], r["zone name"])
        t = int(r["time[cycles since reset]"])
        if r["type"] == "ZONE_START":
            st[k] = t
        elif r["type"] == "ZONE_END" and k in st and r["zone name"] in Z:
            ev[(r["core_x"], r["core_y"])].append((r["zone name"], st.pop(k), t))
    for ci, c in enumerate(calls):
        t0 = c[0]
        t1 = calls[ci + 1][0] if ci + 1 < len(calls) else 1 << 62
        print(f"=== chip {dev} call {ci}")
        for core, v in sorted(ev.items()):
            s = "  ".join(f"{z} {(a - t0) / freq:.2f}-{(b - t0) / freq:.2f}" for z, a, b in v if t0 <= a < t1)
            if s:
                print(f"  {core}: {s}")
