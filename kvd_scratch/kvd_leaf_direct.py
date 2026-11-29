"""Host-only: share of sparse_kv_dispatch link row-copies that are pure leaves (needed at the receiver, no onward
edge), which could be fabric-written straight to the output DRAM page. Same model as kvd_unicast_share.py."""
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvd_unicast_share import C, K, N, direction, rt  # noqa: E402

os.environ.setdefault("SPLIT", "1")
from kvd_packet_groups import rows_of  # noqa: E402  (SPLIT=1: link bit = row hash bit 21)

chip = lambda rc: rc[0] * C + rc[1]


def analyse(layer):
    uk, cnt = rows_of(layer)
    kinv = pow(K.KNUTH, -1, 1 << 32)
    cat = Counter()  # leaf / need_fwd / fwd_only
    link = defaultdict(Counter)  # (chip, dir, link) -> cat counts
    land = Counter()  # chip -> landed row-copies today
    land_l1 = Counter()  # chip -> landed non-leaf
    depth_leaf = Counter()
    dests = in_dest = 0
    for (o, m, tb, ob, lb), n in zip(uk.T.tolist(), cnt.tolist()):
        gg = (((tb << 30) | (ob << 31)) * kinv) & 0xFFFFFFFF
        edges, _ = rt.tree(o, m, rt.order_of(o, m, gg), gg)
        out = defaultdict(list)
        for a, b in edges:
            out[a].append(b)
        dep = {divmod(o, C): 0}
        st = [divmod(o, C)]
        while st:
            x = st.pop()
            for y in out[x]:
                dep[y] = dep[x] + 1
                st.append(y)
        dests += n * bin(m).count("1")
        for a, b in edges:
            need, fwd = m >> chip(b) & 1, bool(out[b])
            c = "leaf" if need and not fwd else "need_fwd" if need else "fwd_only"
            assert fwd or need
            cat[c] += n
            link[(chip(a), direction(a, b), lb)][c] += n
            land[chip(b)] += n
            in_dest += n * need
            if c == "leaf":
                depth_leaf[dep[b]] += n
            else:
                land_l1[chip(b)] += n
    tot = sum(cat.values())
    assert in_dest == dests  # every needed (row, chip) arrives over exactly one tree edge
    print(
        f"=== L{layer}: {tot} link row-copies; " + ", ".join(f"{k} {v} ({100 * v / tot:.1f}%)" for k, v in cat.items())
    )
    ls = np.array([v["leaf"] / sum(v.values()) for v in link.values()])
    lmax = max(link, key=lambda k: sum(link[k].values()))
    v = link[lmax]
    print(
        f"  per link leaf share: min {100 * ls.min():.1f}% mean {100 * ls.mean():.1f}% max {100 * ls.max():.1f}%; "
        f"busiest link {lmax} {sum(v.values())} rows: "
        + ", ".join(f"{k} {100 * v[k] / sum(v.values()):.1f}%" for k in ("leaf", "need_fwd", "fwd_only"))
    )
    r = np.array([land_l1[i] / land[i] for i in range(N)])
    bi = max(range(N), key=lambda i: land[i])
    bl = max(range(N), key=lambda i: land_l1[i])
    print(
        f"  landed per chip today: max {max(land.values())} mean {np.mean(list(land.values())):.0f}; through L1 with "
        f"leaf-direct: max {max(land_l1.values())} mean {np.mean(list(land_l1.values())):.0f}; per-chip kept "
        f"{100 * r.min():.0f}-{100 * r.max():.0f}% (busiest chip {bi}: {land[bi]} -> {land_l1[bi]}; max-L1 chip {bl})"
    )
    tl = sum(depth_leaf.values())
    print("  leaf edges by hop depth:", {k: f"{100 * depth_leaf[k] / tl:.1f}%" for k in sorted(depth_leaf)})
    print(
        f"  DRAM output writes: {dests} needed (row, chip) both ways; leaf-direct {cat['leaf']} by fabric + "
        f"{cat['need_fwd']} gathers from L1 = {cat['leaf'] + cat['need_fwd']}"
    )


for L in [int(x) for x in sys.argv[1].split(",")]:
    analyse(L)
