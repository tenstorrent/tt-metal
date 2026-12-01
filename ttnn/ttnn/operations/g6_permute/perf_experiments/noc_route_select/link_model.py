"""Offline link-load model of the F74 coalesced reads (no device): per-link bytes on each NoC for a NoC rule.

Physical Blackhole frame, 17 x 12 torus. NoC0 routes +x then +y, NoC1 -y then -x (dimension-ordered).
A read's payload returns DRAM endpoint -> core on the NoC it was issued on.
"""
from collections import defaultdict

GX, GY = 17, 12
CORES = [(x, y) for x in list(range(1, 8)) + list(range(11, 15)) for y in range(2, 12)]
# bank -> (NoC0 endpoint, NoC1 endpoint), physical; derived from the coord probe + soc descriptor.
BANKS = {
    0: ((0, 11), (0, 1)),
    1: ((0, 2), (0, 10)),
    2: ((0, 9), (0, 4)),
    3: ((0, 5), (0, 7)),
    4: ((9, 11), (9, 1)),
    5: ((9, 3), (9, 10)),
    6: ((9, 8), (9, 4)),
    7: ((9, 6), (9, 7)),
}


def path(src, dst, noc):
    """Links (from, to) of a dimension-ordered route on the torus."""
    (x, y), (tx, ty) = src, dst
    links = []
    if noc == 0:
        while x != tx:
            nx = (x + 1) % GX
            links.append(((x, y), (nx, y), 0))
            x = nx
        while y != ty:
            ny = (y + 1) % GY
            links.append(((x, y), (x, ny), 0))
            y = ny
    else:
        while y != ty:
            ny = (y - 1) % GY
            links.append(((x, y), (x, ny), 1))
            y = ny
        while x != tx:
            nx = (x - 1) % GX
            links.append(((x, y), (nx, y), 1))
            x = nx
    return links


def hops(src, dst, noc):
    return len(path(src, dst, noc))


def share1(rule, core, bank):
    e0, e1 = BANKS[bank]
    h0, h1 = hops(e0, core, 0), hops(e1, core, 1)
    if rule == "split":
        return 0.5
    if rule == "minhop":
        return 1.0 if h1 < h0 else 0.0 if h0 < h1 else 0.5
    if rule == "prop":
        return round(8 * h0 / (h0 + h1)) / 8
    if rule == "xonly":
        dx0 = (core[0] - e0[0]) % GX
        dx1 = (e1[0] - core[0]) % GX
        return 1.0 if dx1 < dx0 else 0.0
    if rule == "anti":
        return 0.0 if h1 < h0 else 1.0 if h0 < h1 else 0.5
    raise ValueError(rule)


def load(rule, per_core_bank=1.0):
    link = defaultdict(float)
    port = defaultdict(float)
    for c in CORES:
        for b, (e0, e1) in BANKS.items():
            s1 = share1(rule, c, b)
            for noc, s, e in ((0, 1 - s1, e0), (1, s1, e1)):
                if s == 0:
                    continue
                port[(b, noc)] += s * per_core_bank
                for l in path(e, c, noc):
                    link[l] += s * per_core_bank
    return link, port


if __name__ == "__main__":
    for rule in ("split", "minhop", "xonly", "prop", "anti"):
        link, port = load(rule)
        top = sorted(link.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(link.values())
        print(
            f"{rule:7s} max link {max(link.values()):6.1f} (core-bank units)  total link-bytes {tot:7.0f}  "
            f"ports min/max {min(port.values()):5.1f}/{max(port.values()):5.1f}"
        )
        for l, v in top:
            print("        ", l, round(v, 1))
