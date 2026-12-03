# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-round timeline of the split lines (ABLATE_DEFINES=WDE_ZONES log): for rounds 0..N, per line RISC, the injector's
read-barrier / send and the receivers' reserve / recv, relative to the walk start (us). Host-only."""
import sys
from statistics import median
from zones import load, us

occ = load(sys.argv[1])
NR = int(sys.argv[2]) if len(sys.argv) > 2 else 8
cores = sorted({(x, y) for (x, y, r, z) in occ if z == "cmp_matmul"})
t0 = min(occ[(c[0], c[1], "TRISC_0", "cmp_matmul")][0][0] for c in cores)
for risc in ("BRISC", "NCRISC"):
    print(f"== {risc} ({'A' if risc == 'BRISC' else 'B'} line)")
    rows = {
        r: {"res_end": [], "rdb": [], "rdb_start": [], "snd": [], "snd_end": [], "rcv_end": [], "iss": []}
        for r in range(NR)
    }
    for c in cores:
        ev = []
        for z in ("l_res", "l_rdb", "l_snd", "l_rcv", "line_issue"):
            for s, e in occ.get((c[0], c[1], risc, z), []):
                ev.append((s, e, z))
        ev.sort()
        r = -1
        for s, e, z in ev:
            if z == "l_res":
                r += 1
            if r < 0 or r >= NR:
                if z == "line_issue" and r < NR:
                    rows[max(r, 0)]["iss"].append(us(e - s))
                continue
            d = rows[r]
            if z == "l_res":
                d["res_end"].append(us(e - t0))
            elif z == "l_rdb":
                d["rdb"].append(us(e - s))
                d["rdb_start"].append(us(s - t0))
            elif z == "l_snd":
                d["snd"].append(us(e - s))
                d["snd_end"].append(us(e - t0))
            elif z == "l_rcv":
                d["rcv_end"].append(us(e - t0))
            elif z == "line_issue":
                d["iss"].append(us(e - s))
    for r in range(NR):
        d = rows[r]
        f = lambda v: f"{median(v):6.2f}/{max(v):6.2f}" if v else "   -   "
        print(
            f"r{r:2d} res_end {f(d['res_end'])} rdb_start {f(d['rdb_start'])} rdb {f(d['rdb'])} snd {f(d['snd'])} "
            f"snd_end {f(d['snd_end'])} rcv_end {f(d['rcv_end'])} issue(n={len(d['iss'])}) {f(d['iss'])}"
        )
cw = {}
for c in cores:
    v = occ.get((c[0], c[1], "TRISC_0", "c_wb"), [])
    for i, (s, e) in enumerate(v[:NR]):
        cw.setdefault(i, []).append(us(e - t0))
print("compute has delivery d at (p50/max):", " ".join(f"d{i}:{median(v):.2f}/{max(v):.2f}" for i, v in cw.items()))
