"""Per port core (cores with ps_/pr_ zones): the sequence of tail zones of the last run, us from the chip's earliest
kernel start. Also the late hand-off zones (median over workers). usage: zports.py <profile_log_device.csv>"""
import collections, csv, statistics, sys

path = sys.argv[1]
SHOW = {
    "ps_own_pkt0",
    "ps_cbw",
    "ps_far",
    "ps_near",
    "ps_flush",
    "ps_bulk",
    "pr_push0",
    "pr_arr",
    "pr_wait_all",
    "pr_own_first",
    "pr_direct_wait",
    "ps_far_ready",
    "ps_slot",
    "ps_send",
}
WK = ["wr_wait_out", "wr_stage", "wr_stage_bar", "wr_stage_inc", "wr_own"]
with open(path) as f:
    freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.DictReader((l.replace(", ", ",") for l in f)))
by = collections.defaultdict(list)
for r in rows:
    by[r["PCIe slot"]].append(r)
for dev, rs in sorted(by.items()):
    runs = sorted({r["run host ID"] for r in rs if r["zone name"] == "rd_x"}, key=int)
    if not runs:
        continue
    rr = [r for r in rs if r["run host ID"] == runs[-1]]
    ks = sorted(int(r["time[cycles since reset]"]) for r in rr if r["zone name"].endswith("-KERNEL"))
    med = ks[len(ks) // 2]
    ks = [k for k in ks if abs(k - med) < 1350 * 1000]
    t0 = min(ks)
    st = {}
    sp = collections.defaultdict(list)
    for r in sorted(rr, key=lambda r: int(r["time[cycles since reset]"])):
        k = (r["core_x"], r["core_y"], r["RISC processor type"], r["zone name"])
        t = int(r["time[cycles since reset]"])
        if r["type"] == "ZONE_START":
            st[k] = t
        elif r["type"] == "ZONE_END" and k in st:
            s = st.pop(k)
            if s >= t0:
                sp[(r["core_x"], r["core_y"])].append(
                    (r["zone name"], r["RISC processor type"], (s - t0) / freq, (t - t0) / freq)
                )
    print(f"=== chip {dev}")
    agg = collections.defaultdict(list)
    for core, zs in sp.items():
        for z, risc, s, e in zs:
            if z in WK:
                agg[z].append((s, e))
    for z in WK:
        if agg[z]:
            v = agg[z]
            print(
                f"  {z:14s} start med {statistics.median(s for s,_ in v):6.2f} end med {statistics.median(e for _,e in v):6.2f} max {max(e for _,e in v):6.2f}"
            )
    for core, zs in sorted(sp.items()):
        if not any(z.startswith("ps_") for z, *_ in zs):
            continue
        line = []
        for z, risc, s, e in sorted(zs, key=lambda x: x[3]):
            if z in SHOW and e - s >= 0:
                if z in ("ps_bulk", "pr_wait_all"):
                    continue
                line.append(f"{z}[{s:.2f}-{e:.2f}]")
        print(f"  core {core}: " + " ".join(line))
