"""Offline link-load model of 1-page lean programs on BH (17x12 physical torus, DRAM at x=0 / x=9).
NoC0: +x then +y; NoC1: -y then -x (dimension order, wrap). Read data flows DRAM endpoint -> core on the read NoC,
write data core -> DRAM endpoint on the write NoC. Endpoint per (bank, noc) from blackhole_140_arch.yaml relocated
worker_endpoint (and the pre-relocation one as a check). Prints, per cell and rule, the max link load and the
max endpoint load. python3 route_model.py"""
import math
from collections import Counter

import analyze as A

W_PHYS, H_PHYS = 17, 12
DRAM = [
    [(0, 0), (0, 1), (0, 11)],
    [(0, 2), (0, 10), (0, 3)],
    [(0, 9), (0, 4), (0, 8)],
    [(0, 5), (0, 7), (0, 6)],
    [(9, 0), (9, 1), (9, 11)],
    [(9, 2), (9, 10), (9, 3)],
    [(9, 9), (9, 4), (9, 8)],
    [(9, 5), (9, 7), (9, 6)],
]
VIEWS = {
    "relocated": [(0, 2), (1, 2), (1, 2), (1, 2), (2, 0), (2, 0), (2, 0), (2, 0)],
    "old": [(2, 1), (0, 1), (0, 1), (0, 1), (2, 1), (2, 1), (2, 1), (2, 1)],
}


def phys(x, y, W):
    px = x + 1 if x < 7 else x + 3  # logical 0-6 -> 1-7, 7.. -> 10..
    return px, y + 2


def route(src, dst, noc):
    links = []
    x, y = src
    if noc == 0:
        while x != dst[0]:
            nx = (x + 1) % W_PHYS
            links.append((0, "x", x, y))
            x = nx
        while y != dst[1]:
            ny = (y + 1) % H_PHYS
            links.append((0, "y", x, y))
            y = ny
    else:
        while y != dst[1]:
            ny = (y - 1) % H_PHYS
            links.append((1, "y", x, y))
            y = ny
        while x != dst[0]:
            nx = (x - 1) % W_PHYS
            links.append((1, "x", x, y))
            x = nx
    return links


def ep(bank, noc, view):
    return DRAM[bank][VIEWS[view][bank][noc]]


def model(cell, a, groups, W, view):
    link, epl = Counter(), Counter()
    for ((x, y), s, p), sw in zip(a, groups):
        c = phys(x, y, W)
        rn, wn = (1, 0) if sw else (0, 1)
        for q in range(s, s + p):
            rb, wb = A.in_page(cell, q) % 8, q % 8
            e = ep(rb, rn, view)
            for l in route(e, c, rn):
                link[l] += 1
            epl[("r", rn, e)] += 1
            e = ep(wb, wn, view)
            for l in route(c, e, wn):
                link[l] += 1
            epl[("w", wn, e)] += 1
    return max(link.values()), max(epl.values()), sum(link.values())


if __name__ == "__main__":

    def row_rule(a, cell):
        wt = math.ceil(cell[2][3] / 32)
        return [(s // wt) % 3 == 2 for _, s, _ in a]

    for view in VIEWS:
        print("==== view", view)
        for cid, cell in A.CELLS.items():
            total = cell[2][0] * cell[2][1] * math.ceil(cell[2][2] / 32) * math.ceil(cell[2][3] / 32)
            a = A.split(12, 10, total)
            rs = dict(A.rules(12))
            rs["row"] = row_rule
            rs["none"] = lambda a, c: [False] * len(a)
            out = []
            for name, r in rs.items():
                ml, me, tot = model(cell, a, r(a, cell), 12, view)
                out.append(f"{name}:L{ml}/E{me}/T{tot}")
            print(cid, " ".join(out))
