"""stats_round_p2: per chip, per traced call, median start / end of the stats-round zones (us from the call's first
kernel start on that chip). Calls = clusters of kernel starts (gap > 3 us). Usage: tz.py [csv] [zone,zone,...]"""
import collections, csv, statistics as S, sys

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
KEY = (
    sys.argv[2].split(",")
    if len(sys.argv) > 2
    else "wr_rec_bar,ps_rec_wait,ps_fence_wait,ps_far_ready,ps_stats_send,ps_stats_wait,pr_last_wait,pr_done_wait,"
    "pr_last_mc,rd_gamma,rd_wait_stats,rd_gather,c_comb16_in,c_rstd_done,pr_own_first,pr_wait_all".split(",")
)
with open(path) as f:
    freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.DictReader((l.replace(", ", ",") for l in f)))
by = collections.defaultdict(list)
for r in rows:
    by[r["PCIe slot"]].append(r)
for dev, rs in sorted(by.items()):
    ks = sorted(
        {
            int(r["time[cycles since reset]"])
            for r in rs
            if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
        }
    )
    ke = sorted(
        {
            int(r["time[cycles since reset]"])
            for r in rs
            if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_END"
        }
    )
    calls, cur = [], []
    for t in ks:
        if cur and t - cur[-1] > 3 * freq:
            calls.append(cur)
            cur = []
        cur.append(t)
    calls.append(cur)
    calls = [c for c in calls if len(c) > 20]  # drop the spin
    st = {}
    sp = collections.defaultdict(list)
    for r in sorted(rs, key=lambda r: int(r["time[cycles since reset]"])):
        k = (r["core_x"], r["core_y"], r["RISC processor type"], r["zone name"])
        t = int(r["time[cycles since reset]"])
        if r["type"] == "ZONE_START":
            st[k] = t
        elif r["type"] == "ZONE_END" and k in st:
            s = st.pop(k)
            sp[r["zone name"]].append((s, t, r["RISC processor type"]))
    for ci, c in enumerate(calls):
        t0 = c[0]
        tnext = calls[ci + 1][0] if ci + 1 < len(calls) else 1 << 62
        tend = max(e for e in ke if t0 <= e < tnext)
        print(f"=== chip {dev} call {ci} span {(tend - t0) / freq:.2f}")
        for z in KEY:
            v = [((s - t0) / freq, (e - t0) / freq) for s, e, _ in sp.get(z, []) if t0 <= s < tnext]
            if not v:
                continue
            print(
                f"  {z:15s} n={len(v):3d} start med {S.median(s for s,_ in v):6.2f} min {min(s for s,_ in v):6.2f}"
                f"  end med {S.median(e for _,e in v):6.2f} min {min(e for _,e in v):6.2f} max {max(e for _,e in v):6.2f}"
            )
