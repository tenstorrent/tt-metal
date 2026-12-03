# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compute body time of delivery d (end of its B wait -> start of the next A wait, TRISC_0) split by the core's line role
in round d / d+1 (injector of A / B or receiver). Host-only."""
import sys
from statistics import median, mean
from zones import load, us

occ = load(sys.argv[1])
cores = sorted({(x, y) for (x, y, r, z) in occ if z == "cmp_matmul"})


def roles(c, risc):
    ev = []
    for z in ("l_res", "l_snd"):
        for s, e in occ.get((c[0], c[1], risc, z), []):
            ev.append((s, z))
    ev.sort()
    r = -1
    out = set()
    for s, z in ev:
        if z == "l_res":
            r += 1
        else:
            out.add(r)
    return out


groups = {}
for c in cores:
    ra, rb = roles(c, "BRISC"), roles(c, "NCRISC")
    wa = occ[(c[0], c[1], "TRISC_0", "c_wa")]
    wb = occ[(c[0], c[1], "TRISC_0", "c_wb")]
    for d in range(5, len(wa) - 1):
        body = us(wa[d + 1][0] - wb[d][1])
        # rounds whose transfers overlap delivery d's compute: d+1 (and the turn's reads of d+1 / d+2)
        key = ("A" if (d + 1) in ra or (d + 2) in ra else "-") + ("B" if (d + 1) in rb or (d + 2) in rb else "-")
        groups.setdefault(key, []).append(body)
for k, v in sorted(groups.items()):
    print(f"role {k}: n={len(v)} body mean {mean(v):.3f} p50 {median(v):.3f} us")
