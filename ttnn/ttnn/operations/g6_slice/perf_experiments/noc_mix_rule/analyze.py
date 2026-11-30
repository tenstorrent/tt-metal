"""Offline (no device): per rule and grid width, how the swapped cores of 1-page lean cells fall on read banks,
write banks, rows and columns. python3 analyze.py"""
import math
from collections import Counter

NB = 8
CELLS = {  # id: (shape4, begins4, out4)
    834: ((1, 1, 3844, 4160), (0, 0, 0, 4128), (1, 1, 3844, 12)),
    1547: ((1, 6, 77, 256), (0, 0, 0, 64), (1, 6, 77, 192)),
    1148: ((1, 16, 6, 256), (0, 0, 0, 64), (1, 16, 6, 192)),
    1352: ((16, 1, 128, 4160), (0, 0, 0, 4128), (16, 1, 128, 12)),
    1353: ((16, 1, 128, 4160), (0, 0, 0, 4096), (16, 1, 128, 12)),
    1146: ((1, 16, 1, 256), (0, 0, 0, 64), (1, 16, 1, 192)),
    1598: ((1, 6, 129, 256), (0, 0, 0, 0), (1, 6, 129, 64)),
    1063: ((16, 1, 1024, 64), (5, 0, 0, 0), (1, 1, 1024, 64)),
    1520: ((1, 6, 256, 256), (0, 0, 0, 0), (1, 6, 256, 64)),
}


def split(W, H, total):
    n = min(total, W * H)
    big = total % n
    per = total // n
    out, s = [], 0
    for k in range(n):
        p = per + 1 if k < big else per
        out.append(((k % W, k // W), s, p))
        s += p
    return out


def in_page(cell, p):
    n4, b4, m4 = cell
    iht, iwt = math.ceil(n4[2] / 32), math.ceil(n4[3] / 32)
    oht, owt = math.ceil(m4[2] / 32), math.ceil(m4[3] / 32)
    image = p // (oht * owt)
    o0, o1 = image // m4[1], image % m4[1]
    th, tw = (p // owt) % oht, p % owt
    return (((b4[0] + o0) * n4[1] + b4[1] + o1) * iht + b4[2] // 32 + th) * iwt + b4[3] // 32 + tw


def rules(W):
    def pos(skew, ph):
        return lambda a, cell: [(x + skew * y) % 3 == ph for (x, y), _, _ in a]

    def kmod(a, cell):
        return [k % 3 == 2 for k in range(len(a))]

    def bank(a, cell):
        seen = Counter()
        out = []
        for (x, y), s, p in a:
            b = in_page(cell, s) % NB
            out.append(seen[b] % 3 == 2)
            seen[b] += 1
        return out

    return {"k%3": kmod, "skew2": pos(2, 2), "skew1": pos(1, 2), "bank": bank}


for W in (12, 11):
    print(f"==== {W}x10")
    for cid, cell in CELLS.items():
        n4, b4, m4 = cell
        total = m4[0] * m4[1] * math.ceil(m4[2] / 32) * math.ceil(m4[3] / 32)
        a = split(W, 10, total)
        for name, r in rules(W).items():
            g = r(a, cell)
            rb, wb = Counter(), Counter()
            rbs, wbs = Counter(), Counter()
            for ((x, y), s, p), sw in zip(a, g):
                for q in range(s, s + p):
                    b, w = in_page(cell, q) % NB, q % NB
                    rb[b] += 1
                    wb[w] += 1
                    rbs[b] += sw
                    wbs[w] += sw
            rs = " ".join(f"{b}:{rbs[b]}/{rb[b]}" for b in sorted(rb))
            ws = " ".join(f"{b}:{wbs[b]}/{wb[b]}" for b in sorted(wb))
            cols = "".join(str(sum(sw for ((x, y), _, _), sw in zip(a, g) if x == c)) for c in range(W))
            print(f"{cid:5d} {name:6s} n={len(a)} sw={sum(g)} R[{rs}] W[{ws}] cols={cols}")
