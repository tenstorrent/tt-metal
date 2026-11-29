import sys, subprocess, re, collections, statistics as st
f = 1350.0
txt = subprocess.run(["strings", sys.argv[1]], capture_output=True, text=True).stdout.splitlines()
# records in print order; a call = 8 TX blocks. Collect KVT (with start), KVP, KVH per TX, KVB per worker RISC
calls = []  # each: dict
tx_t0 = {}
cur = None
recs = []
for l in txt:
    m = re.search(r"(\d+:\d+)-\d+:(BR|NC): (KV[TPHBW]) (.*)", l)
    if m:
        recs.append((m.group(1), m.group(3), list(map(int, m.group(4).split()))))
# group TX records by kernel start time (KVT field 3)
txs = collections.defaultdict(dict)
for core, kind, v in recs:
    if kind == "KVT":
        txs[(core, v[3])]["T"] = v
order = sorted({v[3] for (c, t), d in txs.items() for v in [d["T"]]})
groups = []
for t in order:
    if not groups or t - groups[-1][-1] > 50000:
        groups.append([t])
    else:
        groups[-1].append(t)
# attach KVP/KVH/KVB in print order: they follow each core's KVT/KVW within the same call; simpler: per core list
per_core = collections.defaultdict(list)
for core, kind, v in recs:
    per_core[core].append((kind, v))
def call_of(t0):
    for i, g in enumerate(groups):
        if g[0] - 50000 <= t0 <= g[-1] + 50000:
            return i
for gi in [int(x) for x in sys.argv[2].split(",")]:
    g = groups[gi]
    lo, hi = g[0] - 50000, g[-1] + 50000
    span_end = 0
    rows = []
    for core, lst in per_core.items():
        cur_t0 = None
        for kind, v in lst:
            if kind == "KVT":
                cur_t0 = v[3] if lo <= v[3] <= hi else None
                if cur_t0:
                    t = v
                    rows.append({"core": core, "d": v[0], "l": v[1], "n": v[2], "t0": v[3], "first": v[8], "exit": v[9],
                                 "fence": v[6]})
            elif kind == "KVP" and cur_t0:
                rows[-1]["pay"] = v[3]
            elif kind == "KVH" and cur_t0:
                rows[-1].setdefault("h", [0] * 64)
                r0 = v[2]
                for j in range(16):
                    rows[-1]["h"][r0 + j] = v[3 + j]
    if not rows:
        continue
    base = min(r["t0"] for r in rows)
    end = max(r["exit"] for r in rows)
    dur = (end - base) / f
    print(f"call {gi}: TX span {dur:.0f} us")
    for r in sorted(rows, key=lambda r: (r["d"], r["l"])):
        act = (r["exit"] - r["first"]) / f
        wire = r["pay"] / 25e3  # us at 25 GB/s
        print(f"  TX d{r['d']} l{r['l']}: {r['n']:5d} pkts, {r['pay'] / 1e6:6.2f} MB, {r['pay'] / max(r['n'], 1):6.0f} B/pkt; "
              f"first send {(r['first'] - base) / f:5.0f} us, last {(r['exit'] - base) / f:5.0f}; wire {wire:5.0f} us "
              f"= {wire / dur * 100:4.1f}% of call, {r['pay'] / max(act, 1) / 1e3:5.1f} GB/s over its send window")
    # timeline: packets per 25 us bucket, all TX summed
    h = [sum(r.get("h", [0] * 64)[j] for r in rows) for j in range(64)]
    last = max([j for j in range(64) if h[j]] + [0])
    print("  pkts per 25 us (8 TX):", h[: last + 1])
    # worker busy
    wb = []
    for core, lst in per_core.items():
        for kind, v in lst:
            if kind == "KVB" and lo <= v[3] <= hi:
                wb.append(v)
    if wb:
        tot = [((v[4] - v[3]) / f, v[5] / f, v[6] / f, v[7]) for v in wb]
        if len(wb[0]) > 8:
            print(f"  per worker RISC (median): forward copies issue {st.median(v[8] for v in wb) / f:.0f} us, rank-page "
                  f"wait {st.median(v[9] for v in wb) / f:.0f} us, write barrier {st.median(v[10] for v in wb) / f:.0f} us"
                  + (f", pre {st.median(v[11] for v in wb) / f:.0f}, landing issue {st.median(v[12] for v in wb) / f:.0f}, "
                     f"post {st.median(v[13] for v in wb) / f:.0f} us" if len(wb[0]) > 11 else ""))
        print(f"  worker RISCs {len(wb)}: lifetime med {st.median(t[0] for t in tot):.0f} us; slot processing med "
              f"{st.median(t[1] for t in tot):.0f} max {max(t[1] for t in tot):.0f} us; own-row placing med "
              f"{st.median(t[2] for t in tot):.0f} max {max(t[2] for t in tot):.0f} us")
