# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Attribution of the walk's exposed delivery from a device profiler log (profile_log_device.csv) of ONE op run with
ABLATE_DEFINES=WDE_ZONES (op_copy kernels). Host-only: no device code.

    python3 zones.py logs/<run>.csv [--per-delivery]
"""

import csv
import sys
from collections import defaultdict
from statistics import mean, median

FREQ_MHZ = 1350.0


def load(path):
    occ = defaultdict(list)  # (x, y, risc, zone) -> [(start, end)]
    open_ = {}
    with open(path) as f:
        next(f)
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            if len(row) < 12:
                continue
            x, y, risc, t, zone, typ = (
                int(row[1]),
                int(row[2]),
                row[3].strip(),
                int(row[5]),
                row[10].strip(),
                row[11].strip(),
            )
            key = (x, y, risc, zone)
            if typ == "ZONE_START":
                open_[key] = t
            elif typ == "ZONE_END" and key in open_:
                occ[key].append((open_.pop(key), t))
    return occ


def us(c):
    return c / FREQ_MHZ


def main():
    path = sys.argv[1]
    per_d = "--per-delivery" in sys.argv
    occ = load(path)
    cores = sorted({(x, y) for (x, y, r, z) in occ if z == "cmp_matmul"})
    print(f"cores with cmp_matmul: {len(cores)}")

    def get(c, risc, z):
        return occ.get((c[0], c[1], risc, z), [])

    # Walk span per core (TRISC_0).
    walk = {c: get(c, "TRISC_0", "cmp_matmul")[0] for c in cores}
    t0 = min(s for s, e in walk.values())
    wl = [us(e - s) for s, e in walk.values()]
    print(f"walk us: min {min(wl):.1f} p50 {median(wl):.1f} max {max(wl):.1f}")
    print(
        f"walk start skew us: {us(max(s for s,e in walk.values()) - t0):.2f}; end spread {us(max(e for s,e in walk.values()) - min(e for s,e in walk.values())):.2f}"
    )

    # Compute waits per delivery (unpack thread).
    wa = {c: [us(e - s) for s, e in get(c, "TRISC_0", "c_wa")] for c in cores}
    wb = {c: [us(e - s) for s, e in get(c, "TRISC_0", "c_wb")] for c in cores}
    nd = max(len(v) for v in wa.values()) if wa else 0
    if nd:
        tot = [sum(wa[c]) + sum(wb[c]) for c in cores]
        print(
            f"compute wait total (A+B) per core us: min {min(tot):.1f} p50 {median(tot):.1f} max {max(tot):.1f}"
            f" | A {median([sum(wa[c]) for c in cores]):.1f} B {median([sum(wb[c]) for c in cores]):.1f} (p50)"
        )
        # Per-delivery body time (gap from end of wait d to start of wait d+1)
        print("deliv  waitA(p50/max)  waitB(p50/max)  total_p50  body_p50")
        for d in range(nd):
            a = [wa[c][d] for c in cores if d < len(wa[c])]
            b = [wb[c][d] for c in cores if d < len(wb[c])]
            t = [wa[c][d] + wb[c][d] for c in cores if d < len(wa[c])]
            body = []
            for c in cores:
                bs = get(c, "TRISC_0", "c_wb")
                as_ = get(c, "TRISC_0", "c_wa")
                if d + 1 < len(as_):
                    body.append(us(as_[d + 1][0] - bs[d][1]))
            if per_d or d < 8 or max(t) > 1.0:
                print(
                    f"{d:5d}  {median(a):6.2f}/{max(a):6.2f}  {median(b):6.2f}/{max(b):6.2f}  {median(t):7.2f}"
                    f"  {median(body) if body else 0:7.2f}"
                )
        # Exposure in head (first 5 deliveries) vs steady.
        head = [sum(wa[c][:5]) + sum(wb[c][:5]) for c in cores]
        steady = [sum(wa[c][5:]) + sum(wb[c][5:]) for c in cores]
        print(
            f"head (d<5) wait p50 {median(head):.1f} us; steady (d>=5) wait p50 {median(steady):.1f} max {max(steady):.1f} us"
        )
        # time to first delivery from walk start
        first = [us(get(c, "TRISC_0", "c_wb")[0][1] - walk[c][0]) for c in cores]
        print(f"first delivery lands after us: p50 {median(first):.2f} max {max(first):.2f}")

    # Line stream zones.
    for risc, name in (("NCRISC", "B line (reader)"), ("BRISC", "A line (writer)")):
        res = {c: [us(e - s) for s, e in get(c, risc, "l_res")] for c in cores}
        rdb = {c: [us(e - s) for s, e in get(c, risc, "l_rdb")] for c in cores}
        snd = {c: [us(e - s) for s, e in get(c, risc, "l_snd")] for c in cores}
        rcv = {c: [us(e - s) for s, e in get(c, risc, "l_rcv")] for c in cores}
        iss = {c: [us(e - s) for s, e in get(c, risc, "line_issue")] for c in cores}
        if not any(res.values()):
            continue
        f = lambda dd: median([sum(v) for v in dd.values()])
        allsnd = [x for v in snd.values() for x in v]
        allrdb = [x for v in rdb.values() for x in v]
        allrcv = [x for v in rcv.values() for x in v]
        alliss = [x for v in iss.values() for x in v]
        print(
            f"{name}: per-core sums p50: reserve-wait {f(res):.1f}  read-barrier {f(rdb):.1f}  send {f(snd):.1f}"
            f"  recv {f(rcv):.1f}  issue {f(iss):.1f} us"
        )
        if allsnd:
            print(
                f"   per send: p50 {median(allsnd):.2f} max {max(allsnd):.2f}; per rdb p50 {median(allrdb):.2f} max "
                f"{max(allrdb):.2f}; per recv p50 {median(allrcv):.2f}; per issue p50 {median(alliss):.2f} max {max(alliss):.2f} (n={len(alliss)})"
            )


if __name__ == "__main__":
    main()


def extra():
    occ = load(sys.argv[1])
    thr = defaultdict(int)
    for (x, y, risc, z), v in occ.items():
        if z == "c_thr":
            thr[(x, y)] += len(v)
    print(f"cores with throttled matmul passes: {len(thr)} (first-16 capped counts sum {sum(thr.values())})")


if __name__ == "__main__":
    extra()
