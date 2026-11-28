"""stats_round_v2 timeline: per chip, per traced call (kernel-start clusters, gap > 3 us, > 20 starts), per PORT core
(cores running ps_*/pr_* zones) every zone start/end (us from the chip's call t0 = first kernel start), plus the worker
summary (rd_wait_stats end med/max, wr_rec_bar end max). Usage: tl.py csv [calls to show, default last 3]"""
import collections, csv, statistics as S, sys

path = sys.argv[1]
ncalls = int(sys.argv[2]) if len(sys.argv) > 2 else 3
with open(path) as f:
    freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.DictReader((l.replace(", ", ",") for l in f)))
by = collections.defaultdict(list)
for r in rows:
    by[r["PCIe slot"]].append(r)
agg = collections.defaultdict(list)
for dev, rs in sorted(by.items()):
    ks = sorted(
        {
            int(r["time[cycles since reset]"])
            for r in rs
            if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
        }
    )
    calls, cur = [], []
    for t in ks:
        if cur and t - cur[-1] > 3 * freq:
            calls.append(cur)
            cur = []
        cur.append(t)
    calls.append(cur)
    calls = [c for c in calls if len(c) > 20][-ncalls:]
    st, spans = {}, []
    for r in sorted(rs, key=lambda r: int(r["time[cycles since reset]"])):
        k = (r["core_x"], r["core_y"], r["RISC processor type"], r["zone name"])
        t = int(r["time[cycles since reset]"])
        if r["type"] == "ZONE_START":
            st[k] = t
        elif r["type"] == "ZONE_END" and k in st:
            spans.append((k, st.pop(k), t))
    ports = {(k[0], k[1]) for k, _, _ in spans if k[3].startswith(("ps_", "pr_"))}
    for ci, c in enumerate(calls):
        t0 = c[0]
        t1 = t0 + 40 * freq
        us = lambda t: (t - t0) / freq
        print(f"=== chip {dev} call {ci}")
        for p in sorted(ports):
            ev = sorted((s, e, k[2][:2], k[3]) for k, s, e in spans if (k[0], k[1]) == p and t0 <= s < t1)
            ev = [x for x in ev if not x[3].endswith("-FW")]
            print(
                f"  port {p}: "
                + " ".join(
                    f"{z}@{us(s):.2f}-{us(e):.2f}"
                    for s, e, _, z in ev
                    if not z.endswith("KERNEL") or z.startswith("BRISC")
                )
            )
        w = [us(e) for k, s, e in spans if k[3] == "rd_wait_stats" and t0 <= s < t1]
        rb = [us(e) for k, s, e in spans if k[3] == "wr_rec_bar" and t0 <= s < t1]
        if w:
            print(
                f"  workers: rec_bar end max {max(rb):.2f} med {S.median(rb):.2f} | rd_wait_stats end med {S.median(w):.2f} max {max(w):.2f}"
            )
            agg["stats_seen_med"].append(S.median(w))
            agg["rec_bar_max"].append(max(rb))
for k, v in agg.items():
    print(f"ALL {k}: mean {S.mean(v):.2f} min {min(v):.2f} max {max(v):.2f} (n={len(v)})")
