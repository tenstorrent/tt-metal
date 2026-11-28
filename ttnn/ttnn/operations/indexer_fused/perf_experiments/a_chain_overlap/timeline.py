"""Cross-chip k / w chain timeline of one synced profile (test_ac.py::test_synced with AC=trace=1), R = 1 row per cell.

usage: python3 timeline.py <profile_log_device.csv> [call index among the traced calls, default 2] [--ports]

Chip clocks aligned per ring hop from the fabric events (min send->land both ways, NTP style). Times in us from the
earliest kernel start of the call over all chips (aligned clock)."""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

MHZ = 1350.0
AH = 7
path = sys.argv[1]
ci = (
    int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 2
)  # --direct=<dir2 mask>: R = the 2-hop sender
show_ports = "--ports" in sys.argv
df = pd.read_csv(path, skiprows=1, low_memory=False)
df.columns = [c.strip() for c in df.columns]
for c in ("zone name", "type", "RISC processor type"):
    df[c] = df[c].astype(str).str.strip()
T = "time[cycles since reset]"
G, S_t, Rb = 4, 20, 5


DIRECT = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--direct=")), None)


def role(p, part, m, o_t=0):
    d = ((m + o_t) % S_t if part == 0 else m) // Rb
    if DIRECT is not None:
        if p == d:
            return ("F", None)
        df_ = (d - p) % G
        if df_ == 1:
            return ("S", 0)
        if df_ == G - 1:
            return ("S", 1)
        return ("R", (DIRECT >> p) & 1)
    n_fwd = (G - (m & 1)) // 2
    n_bwd = G - 1 - n_fwd
    if p == d:
        return ("F", None)
    df_ = (d + G - p) % G
    db = (p + G - d) % G
    if 1 <= df_ <= n_fwd:
        return ("S" if df_ == n_fwd else "R", 0)
    return ("S" if db == n_bwd else "R", 1)


def calls_of(d):
    traced = sorted(d[d["trace id counter"].notna()]["run host ID"].unique())
    return [r for r in traced if (d["run host ID"] == r).sum() > 100]


def xy_cell(x, y):
    lx = x - 1 if x <= 7 else x - 3
    return (lx - 8) * AH + (y - 3)


devs = sorted(df["PCIe slot"].unique())
ev = {dv: df[(df["PCIe slot"] == dv) & (df["run host ID"] == calls_of(df[df["PCIe slot"] == dv])[ci])] for dv in devs}
posts, lands, sends, pulls, marks, zones, kstart, kend = {}, {}, {}, {}, {}, {}, {}, {}
for dv, d in ev.items():
    ts = d[d["type"] == "TS_DATA"]

    def sel(n):
        s = ts[ts["zone name"] == n]
        return list(zip(s["data"].astype("int64"), s[T], s["core_x"], s["core_y"]))

    posts[dv] = [(v >> 16, (v >> 8) & 0xFF, v & 0xFF, t, (x, y)) for v, t, x, y in sel("x_post")]
    lands[dv] = [(v >> 16, (v >> 8) & 0xFF, v & 0xFF, t, (x, y)) for v, t, x, y in sel("x_land")]
    sends[dv] = [
        (xy_cell((v >> 40) & 0xFF, (v >> 32) & 0xFF), v & 0xFFFFFFFF, t, (x, y)) for v, t, x, y in sel("x_send")
    ]
    pulls[dv] = [(xy_cell((v >> 40) & 0xFF, (v >> 32) & 0xFF), t, (x, y)) for v, t, x, y in sel("x_pull")]
    marks[dv] = {(n, v): t for n in ("x_cache", "x_wout") for v, t, x, y in sel(n)}
    k = d[d["zone name"].str.endswith("-KERNEL")]
    kstart[dv] = k[k["type"] == "ZONE_START"][T].min()
    kend[dv] = k[k["type"] == "ZONE_END"][T].max()
    zz = defaultdict(list)
    z = d[d["zone name"].str.startswith(("a_", "p_", "q_wr"))]
    for (name, x, y, risc), g in z.groupby(["zone name", "core_x", "core_y", "RISC processor type"]):
        st = g[g["type"] == "ZONE_START"][T].to_numpy()
        en = g[g["type"] == "ZONE_END"][T].to_numpy()
        for a, b in zip(st, en):
            zz[(name, (x, y))].append((risc, a, b))
    zones[dv] = zz

cell_xy = {dv: {c: xy for c, *_, xy in posts[dv] + lands[dv]} for dv in devs}
ncell = S_t
# TP index: the chip whose cells c in [p*Rb, (p+1)*Rb) post no k entry
tp = {}
for dv in devs:
    posted_k = {c for c, part, dr, t, xy in posts[dv] if part == 0}
    fin = sorted(set(range(ncell)) - posted_k)
    tp[dv] = fin[0] // Rb if fin else -1
chip = {tp[dv]: dv for dv in devs}
port_x = {dv: sorted({xy for *_, xy in sends[dv]}) for dv in devs}
port_dir = {(dv, xy): i % 2 for dv in devs for i, xy in enumerate(port_x[dv])}


def match(src, dst, dr):
    out = []
    lk = {(c, part): t for c, part, d_, t, xy in lands[dst] if d_ == dr}
    for c, nbytes, t, pxy in sends[src]:
        if port_dir[(src, pxy)] != dr:
            continue
        part = 0 if nbytes > 4096 else 1
        sp_ = next(q for q, dv in chip.items() if dv == src)
        if role(sp_, part, c)[0] != "S":
            continue
        if (c, part) in lk:
            out.append((part, c, t, lk[(c, part)]))
    return out


off = {0: 0.0}
for p in range(G - 1):
    a, b = chip[p], chip[p + 1]
    f, bw = match(a, b, 0), match(b, a, 1)
    mf = min(l - s for *_, s, l in f)
    mb = min(l - s for *_, s, l in bw)
    o = (mf - mb) / 2
    off[p + 1] = off[p] + o
    print(f"   hop {p}<->{p + 1}: min transit {(mf + mb) / 2 / MHZ:.2f} us (send -> landing seen by writer)")
t0 = min(kstart[chip[p]] - off[p] for p in range(G))


def us(p, t):
    return (t - off[p] - t0) / MHZ


print(
    f"== call {ci}: chips (tp -> pcie) {chip}; kernel start/end: "
    + ", ".join(f"p{p} {us(p, kstart[chip[p]]):.2f}/{us(p, kend[chip[p]]):.2f}" for p in range(G))
)


def zone(p, name, c, end, risc="TRISC_1"):
    xy = cell_xy[chip[p]].get(c)
    lst = [e for e in zones[chip[p]].get((name, xy), []) if risc is None or e[0] == risc]
    if not lst:
        return np.nan
    return us(p, min(e[1] for e in lst) if end == 0 else max(e[2] for e in lst))


def ev_time(lst, p, c, part, dr=None):
    v = [t for cc, pp, d_, t, xy in lst if cc == c and pp == part and (dr is None or d_ == dr)]
    return us(p, min(v)) if v else np.nan


def send_time(p, c, part):
    v = [t for cc, nb, t, pxy in sends[chip[p]] if cc == c and (nb > 4096) == (part == 0)]
    return us(p, min(v)) if v else np.nan


rows = []
for c in range(ncell):
    for part in (0, 1):
        rec = {"m": c, "pt": "kw"[part]}
        for p in range(G):
            r, dr = role(p, part, c)
            if r == "S":
                k = f"S{'fb'[dr]}"
                rec[k + "_post"] = ev_time(posts[chip[p]], p, c, part)
                rec[k + "_send"] = send_time(p, c, part)
            elif r == "R":
                rec["R_dir"] = "fb"[dr]
                rec["R_land"] = ev_time(lands[chip[p]], p, c, part)
                rec["R_post"] = ev_time(posts[chip[p]], p, c, part)
                rec["R_send"] = send_time(p, c, part)
            else:
                rec["F_p"] = p
                rec["F_landf"] = ev_time(lands[chip[p]], p, c, part, 0)
                rec["F_landb"] = ev_time(lands[chip[p]], p, c, part, 1)
                if part == 0:
                    rec["F_ln0"] = zone(p, "a_ln", c, 0)
                    rec["F_ln1"] = zone(p, "a_ln", c, 1, "TRISC_2")
                    t = marks[chip[p]].get(("x_cache", c))
                    rec["F_out"] = us(p, t) if t is not None else np.nan
                else:
                    rec["F_wfin1"] = zone(p, "a_wfin", c, 1, "TRISC_2")
                    t = marks[chip[p]].get(("x_wout", c))
                    rec["F_out"] = us(p, t) if t is not None else np.nan
                rec["F_wr"] = zone(p, "a_wr", c, 1, "BRISC")
        rows.append(rec)
r = pd.DataFrame(rows).set_index(["m", "pt"])
cols = [
    c
    for c in [
        "Sf_post",
        "Sf_send",
        "Sb_post",
        "Sb_send",
        "R_dir",
        "R_land",
        "R_post",
        "R_send",
        "F_p",
        "F_landf",
        "F_landb",
        "F_ln0",
        "F_ln1",
        "F_wfin1",
        "F_out",
        "F_wr",
    ]
    if c in r.columns
]
pd.set_option("display.width", 250)
print(r[cols].round(2).to_string())
kmm = [zone(p, "a_kmm", c, 1) for p in range(G) for c in range(ncell)]
wmm = [zone(p, "a_wmm", c, 1) for p in range(G) for c in range(ncell)]
print(f"   a_kmm end (TRISC_1) min {np.nanmin(kmm):.2f} med {np.nanmedian(kmm):.2f} max {np.nanmax(kmm):.2f}")
print(f"   a_wmm end (TRISC_1) min {np.nanmin(wmm):.2f} med {np.nanmedian(wmm):.2f} max {np.nanmax(wmm):.2f}")
for p in range(G):
    qw = [us(p, e[2]) for (n, xy), l in zones[chip[p]].items() if n == "q_wr" for e in l]
    print(
        f"   p{p} span {us(p, kend[chip[p]]) - us(p, kstart[chip[p]]):.2f} start {us(p, kstart[chip[p]]):.2f}: a_wr end max {max(zone(p, 'a_wr', c, 1, 'BRISC') for c in range(ncell)):.2f}"
        + (f" q_wr end max {max(qw):.2f}" if qw else "")
    )
if show_ports:
    for p in range(G):
        dv = chip[p]
        for pxy in port_x[dv]:
            sl = sorted((us(p, t), c, "kw"[nb <= 4096]) for c, nb, t, q in sends[dv] if q == pxy)
            pl = sorted((us(p, t), c) for c, t, q in pulls[dv] if q == pxy)
            print(
                f"   p{p} port {'FB'[port_dir[(dv, pxy)]]}{port_x[dv].index(pxy) // 2} send: "
                + " ".join(f"{t:.1f}:{pt}{c}" for t, c, pt in sl)
            )
if "--transit" in sys.argv:
    for p in range(G):
        for dr in (0, 1):
            q = (p + (1 if dr == 0 else G - 1)) % G
            m = match(chip[p], chip[q], dr)
            m = sorted(
                (us(p, s), us(q, l), part, c, pxy)
                for part, c, s, l in [(pp, cc, s, l) for pp, cc, s, l in m]
                for pxy in [None]
            )
            print(
                f"   p{p}->p{q} {'FB'[dr]}: " + " ".join(f"{'kw'[pt]}{c}:{s:.1f}+{l - s:.2f}" for s, l, pt, c, _ in m)
            )
