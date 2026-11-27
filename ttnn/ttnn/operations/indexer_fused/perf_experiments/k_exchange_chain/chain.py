"""Cross-chip k-chain timeline of one synced profile (test_kx_chain.py::test_synced with KX=trace=1).

usage: python3 chain.py <profile_log_device.csv> [call index among the traced calls, default 2 | all]

Chip clocks are aligned per ring hop from the fabric events themselves (NTP style): for the pair (p, p+1),
  min over k/w entries of (x_land on p+1 - x_send on p)  = off + transit
  min over k/w entries of (x_land on p - x_send on p+1)  = -off + transit
so off = (fwd - bwd) / 2 assuming the shortest transit is the same both ways. Times in us relative to the earliest
kernel start of the call over all chips (aligned clock)."""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

MHZ = 1350.0
AH = 7  # A cells per column (Kimi S640: 20 cells on 3 x 7)
path = sys.argv[1]
which = sys.argv[2] if len(sys.argv) > 2 else "2"
df = pd.read_csv(path, skiprows=1, low_memory=False)
df.columns = [c.strip() for c in df.columns]
for c in ("zone name", "type", "RISC processor type"):
    df[c] = df[c].astype(str).str.strip()
T = "time[cycles since reset]"


def calls_of(d):
    traced = sorted(d[d["trace id counter"].notna()]["run host ID"].unique())
    return [r for r in traced if (d["run host ID"] == r).sum() > 100]


devs = sorted(df["PCIe slot"].unique())
per_dev_calls = {dv: calls_of(df[df["PCIe slot"] == dv]) for dv in devs}
ncalls = min(len(v) for v in per_dev_calls.values())
call_ids = range(ncalls) if which == "all" else [int(which)]


def analyse(ci):
    ev = {}
    for dv in devs:
        d = df[(df["PCIe slot"] == dv) & (df["run host ID"] == per_dev_calls[dv][ci])]
        ev[dv] = d
    # chip TP index from the k FIN cells (cells that land k but never post k)
    posts, lands, sends, zones, kstart, kend, cmarks = {}, {}, {}, {}, {}, {}, {}
    for dv, d in ev.items():
        ts = d[d["type"] == "TS_DATA"]
        p = ts[ts["zone name"] == "x_post"]
        posts[dv] = [
            (int(v) >> 16, (int(v) >> 8) & 0xFF, int(v) & 0xFF, t, (x, y))
            for v, t, x, y in zip(p["data"], p[T], p["core_x"], p["core_y"])
        ]
        l = ts[ts["zone name"] == "x_land"]
        lands[dv] = [
            (int(v) >> 16, (int(v) >> 8) & 0xFF, int(v) & 0xFF, t, (x, y))
            for v, t, x, y in zip(l["data"], l[T], l["core_x"], l["core_y"])
        ]
        s = ts[ts["zone name"] == "x_send"]
        sends[dv] = [
            ((int(v) >> 40) & 0xFF, (int(v) >> 32) & 0xFF, int(v) & 0xFFFFFFFF, t, (x, y))
            for v, t, x, y in zip(s["data"], s[T], s["core_x"], s["core_y"])
        ]
        cts = ts[ts["zone name"].isin(["x_cs0", "x_cs1", "x_rw", "x_rd", "x_fw", "x_fd"])]
        cmarks[dv] = {
            (n, (x, y), r): t
            for n, x, y, r, t in zip(cts["zone name"], cts["core_x"], cts["core_y"], cts["RISC processor type"], cts[T])
        }
        k = d[d["zone name"].str.endswith("-KERNEL")]
        kstart[dv] = k[k["type"] == "ZONE_START"][T].min()
        kend[dv] = k[k["type"] == "ZONE_END"][T].max()
        z = d[d["zone name"].str.startswith(("a_", "p_"))]
        zz = defaultdict(list)
        for (name, x, y, risc), g in z.groupby(["zone name", "core_x", "core_y", "RISC processor type"]):
            st = g[g["type"] == "ZONE_START"][T].to_numpy()
            en = g[g["type"] == "ZONE_END"][T].to_numpy()
            for a, b in zip(st, en):
                zz[(name, (x, y))].append((risc, a, b))
        zones[dv] = zz
    cell_xy = defaultdict(dict)  # per chip: cell -> profiler (physical) xy
    for dv in devs:
        for c, part, dr, t, xy in posts[dv] + lands[dv]:
            cell_xy[dv][c] = xy
    ncell = max(len(v) for v in cell_xy.values())

    def xy_cell(x, y):  # translated coords in the packet descriptor -> cell index (A region x 8.., rows 1..AH)
        lx = x - 1 if x <= 7 else x - 3
        return (lx - 8) * AH + (y - 3)

    # TP index: FIN k cells on chip p are the rows whose stripe owner is p
    tp = {}
    for dv in devs:
        posted_k = {c for c, part, dr, t, xy in posts[dv] if part == 0}
        fin = sorted(set(range(ncell)) - posted_k)
        tp[dv] = fin[0] * 4 // ncell if fin else -1
    chip = {tp[dv]: dv for dv in devs}
    G = len(devs)
    # port direction from the port's x (ports in logical row 0: (FWD,0),(BWD,0),(FWD,1),(BWD,1) left to right)
    port_x = {dv: sorted({xy for *_, xy in sends[dv]}) for dv in devs}
    port_dir = {(dv, xy): i % 2 for dv in devs for i, xy in enumerate(port_x[dv])}

    def match(src, dst, dr):
        """(send time on src, land time on dst) per entry going src -> dst in direction dr."""
        out = []
        lk = {(c, part): t for c, part, d_, t, xy in lands[dst] if d_ == dr}
        for x, y, nbytes, t, pxy in sends[src]:
            if port_dir[(src, pxy)] != dr:
                continue
            c = xy_cell(x, y)
            part = 0 if nbytes > 4096 else 1
            if (c, part) in lk:
                out.append((part, c, t, lk[(c, part)]))
        return out

    # offsets: clk[p] - clk[0]
    off = {0: 0.0}
    transit = {}
    for p in range(G - 1):
        a, b = chip[p], chip[p + 1]
        f = match(a, b, 0)
        bw = match(b, a, 1)
        mf = min(l - s for *_, s, l in f)
        mb = min(l - s for *_, s, l in bw)
        o = (mf - mb) / 2  # clk_b - clk_a
        for part in (0, 1):
            tr = sorted((l - s - o) / MHZ for pp, c, s, l in f if pp == part) + sorted(
                (l - s + o) / MHZ for pp, c, s, l in bw if pp == part
            )
            if tr:
                print(
                    f"   hop {p}<->{p + 1} {'kw'[part]} transit min {min(tr):.2f} med {np.median(tr):.2f} max {max(tr):.2f}"
                )
        off[p + 1] = off[p] + o
        transit[(p, p + 1)] = (mf + mb) / 2 / MHZ
    # closure check on the ring wrap (p = G-1 -> 0)
    a, b = chip[G - 1], chip[0]
    f = match(a, b, 0)
    bw = match(b, a, 1)
    if f and bw:
        mf = min(l - s for *_, s, l in f)
        mb = min(l - s for *_, s, l in bw)
        o = (mf - mb) / 2
        closure = (off[G - 1] + o - off[0]) / MHZ
        transit[(G - 1, 0)] = (mf + mb) / 2 / MHZ
    else:
        closure = float("nan")

    def al(p, t):  # chip p local cycles -> aligned cycles (chip 0 clock)
        return t - off[p]

    t0 = min(al(p, kstart[chip[p]]) for p in range(G))
    us = lambda p, t: (al(p, t) - t0) / MHZ
    print(
        f"== call {ci}: chips (tp -> pcie) {chip}; min transit per hop (us) "
        + ", ".join(f"{k}:{v:.2f}" for k, v in transit.items())
        + f"; ring closure {closure:+.2f} us"
    )
    print(
        "   kernel start / end per chip (us): "
        + ", ".join(f"p{p}: {us(p, kstart[chip[p]]):.2f}/{us(p, kend[chip[p]]):.2f}" for p in range(G))
    )
    for p in range(G):
        dv = chip[p]
        fz = {k: v for k, v in zones[dv].items() if k[0] == "p_fence"}
        fe = [(us(p, a), us(p, b)) for (n, xy), lst in fz.items() for r, a, b in lst]
        if fe:
            print(
                f"   p{p} p_fence start {min(a for a, b in fe):.2f}-{max(a for a, b in fe):.2f} "
                f"end {min(b for a, b in fe):.2f}-{max(b for a, b in fe):.2f}"
            )

    def zone(p, name, xy, which_end, risc=None):
        lst = zones[chip[p]].get((name, xy), [])
        if risc:
            lst = [e for e in lst if e[0] == risc]
        if not lst:
            return np.nan
        v = [e[1] if which_end == 0 else e[2] for e in lst]
        return us(p, min(v) if which_end == 0 else max(v))

    rows = []
    for c in range(ncell):
        rec = {"cell": c}
        for p in range(G):
            dv = chip[p]
            xy = cell_xy[dv].get(c)
            kp = [(dr, t) for cc, part, dr, t, _ in posts[dv] if cc == c and part == 0]
            kl = [(dr, t) for cc, part, dr, t, _ in lands[dv] if cc == c and part == 0]
            if kp and kl:
                role = "R"
            elif kp:
                role = "S"
            else:
                role = "F"
            for dr, t in kp:
                rec[f"{role}{'fb'[dr]}_post"] = us(p, t)
            for dr, t in kl:
                rec[f"{role}{'fb'[dr]}_land"] = us(p, t)
            rec[f"{role}{'fb'[kp[0][0]] if kp else ''}_kmm"] = zone(p, "a_kmm", xy, 1, "TRISC_1")

            def mark(n, risc):
                t = cmarks[dv].get((n, xy, risc))
                return np.nan if t is None else us(p, t)

            if role == "S":
                rec[f"S{'fb'[kp[0][0]]}_cs0"] = mark("x_cs0", "TRISC_0")
                rec[f"S{'fb'[kp[0][0]]}_cs1"] = mark("x_cs1", "TRISC_2")
            if role == "R":
                rec[f"R{'fb'[kp[0][0]]}_krel0"] = zone(p, "a_krel", xy, 0, "TRISC_1")
                rec[f"R{'fb'[kp[0][0]]}_rw"] = mark("x_rw", "TRISC_0")
                rec[f"R{'fb'[kp[0][0]]}_rd"] = mark("x_rd", "TRISC_2")
            if role == "F":
                rec["F_fw"] = mark("x_fw", "TRISC_0")
                rec["F_fd"] = mark("x_fd", "TRISC_2")
            if role == "F":
                rec["F_wmm"] = zone(p, "a_wmm", xy, 1, "TRISC_1")
                rec["F_ln0"] = zone(p, "a_ln", xy, 0, "TRISC_1")
                rec["F_ln1"] = zone(p, "a_ln", xy, 1, "TRISC_2")
                rec["F_chip"] = p
        rows.append(rec)
    r = pd.DataFrame(rows).set_index("cell")
    cols = [
        c
        for c in [
            "Sf_kmm",
            "Sf_cs0",
            "Sf_cs1",
            "Sf_post",
            "Rf_land",
            "Rf_rw",
            "Rf_rd",
            "Rf_post",
            "Ff_land",
            "Sb_kmm",
            "Sb_cs1",
            "Sb_post",
            "Rb_land",
            "Rb_rw",
            "Rb_rd",
            "Rb_post",
            "Fb_land",
            "F_wmm",
            "F_fw",
            "F_fd",
            "F_ln0",
            "F_ln1",
            "F_chip",
        ]
        if c in r.columns
    ]
    r = r[cols]
    print(r.round(2).to_string())
    # port sends per chip/port in time order
    for p in range(G):
        dv = chip[p]
        for pxy in port_x[dv]:
            lst = sorted((us(p, t), xy_cell(x, y), "kw"[nb <= 4096]) for x, y, nb, t, q in sends[dv] if q == pxy)
            print(
                f"   p{p} port {'FB'[port_dir[(dv, pxy)]]}{port_x[dv].index(pxy) // 2}: "
                + " ".join(f"{t:.1f}:{part}{c}" for t, c, part in lst)
            )
    return r


for ci in call_ids:
    analyse(ci)
