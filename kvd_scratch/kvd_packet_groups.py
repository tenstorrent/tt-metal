"""Host-only: can sparse_kv_dispatch forward packets whole? Groups GLM-5.3 rows by tree / next-hop behaviour.

Same model as kvd_unicast_share.py (kvd2d_routing rule, owner (g // 160) % 32, 8x4 torus XY). B = 12 rows a packet.
Link split: rows of a group split over 2 links by the row hash (bit 21) when SPLIT=1 (v3 splits per planner, ~even).
"""
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvd_unicast_share import C, K, MAX_ROWS, N, STRIPE, T, load_file, rt  # noqa: E402

B = 12
SPLIT = int(os.environ.get("SPLIT", "0"))


def rows_of(layer):
    nat = next(iter(load_file(f"{T}/dsa_topk_indices_layer_{layer}/rows_00000000_00005120.safetensors").values()))
    nat = nat.astype(np.int64).reshape(N, -1)
    masks = np.zeros(MAX_ROWS, dtype=np.int64)
    for i in range(N):
        u = np.unique(nat[i])
        u = u[(u >= 0) & (u < MAX_ROWS)]
        masks[u] |= 1 << i
    g = np.nonzero(masks)[0]
    o = (g // STRIPE) % N
    m = masks[g] & ~(np.int64(1) << o)
    k = m != 0
    g, o, m = g[k], o[k], m[k]
    h = (g * K.KNUTH) & 0xFFFFFFFF
    key = np.stack([o, m, (h >> 30) & 1, (h >> 31) & 1, ((h >> 21) & 1) if SPLIT else np.zeros_like(o)])
    return np.unique(key, axis=1, return_counts=True)


def chip(rc):
    return rc[0] * C + rc[1]


def wpct(sizes, thr):
    s = np.array(sizes)
    return 100 * s[s >= thr].sum() / s.sum()


def analyse(layer):
    uk, cnt = rows_of(layer)
    kinv = pow(K.KNUTH, -1, 1 << 32)
    trees = Counter()  # (owner, mask, edges, link) -> rows
    tree_info = {}
    for (o, m, tb, ob, lb), n in zip(uk.T.tolist(), cnt.tolist()):
        gg = (((tb << 30) | (ob << 31)) * kinv) & 0xFFFFFFFF
        edges, _ = rt.tree(o, m, rt.order_of(o, m, gg), gg)
        ek = (o, m, frozenset(edges), lb)
        trees[ek] += n
        tree_info[ek] = edges
    # 1. identical trees
    sizes = list(trees.values())
    per_owner = Counter(k[0] for k in trees)
    rows = sum(sizes)
    print(
        f"=== L{layer} (link split {SPLIT}): {rows} rows, {len(trees)} distinct trees; per owner "
        f"mean {np.mean(list(per_owner.values())):.0f}, min {min(per_owner.values())}, max {max(per_owner.values())}"
    )
    print(
        f"  rows/tree: mean {np.mean(sizes):.2f}, median {np.median(sizes):.0f}, max {max(sizes)}; "
        f"rows in trees >=12: {wpct(sizes, 12):.1f}%, >=6: {wpct(sizes, 6):.1f}%; trees of 1 row: "
        f"{100 * sum(1 for s in sizes if s == 1) / len(sizes):.0f}% of trees, {wpct(sizes, 1) - wpct(sizes, 2):.1f}% of rows"
    )

    # 2. per (chip, incoming edge[, link]): group by (outgoing edge set, needed here); 2b: by the whole subtree below
    hop = Counter()
    sub = Counter()
    relay_copies = gathers = owner_copies = 0
    relay_by_chip = Counter()
    for ek, n in trees.items():
        o, m, _, lb = ek
        edges = tree_info[ek]
        out = defaultdict(list)
        for a, b in edges:
            out[a].append(b)
        gathers += n * bin(m).count("1")
        oc = divmod(o, C)
        owner_copies += n * len(out[oc])

        def below(b):  # (edges, destinations) of the subtree hanging below chip b
            es, ds, st = [], [], [b]
            while st:
                x = st.pop()
                if m >> chip(x) & 1:
                    ds.append(chip(x))
                for y in out[x]:
                    es.append((x, y))
                    st.append(y)
            return frozenset(es), frozenset(ds)

        for a, b in edges:
            if a != oc:
                relay_copies += n
                relay_by_chip[chip(a)] += n
            hop[(a, b, lb, frozenset(out[b]), m >> chip(b) & 1)] += n
            sub[(a, b, lb, below(b), a == oc)] += n
    hs, ss = list(hop.values()), list(sub.values())
    print(
        f"  per-hop regroup: {len(hs)} groups over {len(set(k[:3] for k in hop))} (in-edge, link); rows/group mean "
        f"{np.mean(hs):.0f}, median {np.median(hs):.0f}; row-copies in groups >=12: {wpct(hs, 12):.1f}%"
    )
    print(
        f"  same subtree below the edge (whole packet to the leaves): {len(ss)} groups, rows/group mean "
        f"{np.mean(ss):.1f}, median {np.median(ss):.0f}; row-copies in groups >=12: {wpct(ss, 12):.1f}%, >=6: {wpct(ss, 6):.1f}%"
    )

    # 3. NoC ops. Today: one per row-copy on an edge out of a relay chip + one per gathered row (owner sends: per row
    # DRAM reads, unchanged in every scheme, listed apart). Whole packets: ops per packet-copy on each relay edge.
    def relay_ops(group_rows_edges, thr):
        ops = 0
        for n, nre in group_rows_edges:
            ops += math.ceil(n / B) * nre if n >= thr else n * nre
        return ops

    tre = []
    for ek, n in trees.items():
        oc = divmod(ek[0], C)
        tre.append((n, sum(1 for a, _ in tree_info[ek] if a != oc)))
    # bound: relay edges carry ceil(rows / B) packets per (edge, link, subtree below) group, merged across owners
    sub_relay = sum(math.ceil(n / B) for k, n in sub.items() if not k[4])
    base = relay_copies + gathers
    print(
        f"  NoC ops today: relay row-copies {relay_copies} + gathers {gathers} = {base} "
        f"(+ owner per-row reads {owner_copies}); busiest chip relay copies {max(relay_by_chip.values())}"
    )
    for thr in (12, 6, 1):
        r = relay_ops(tre, thr)
        print(
            f"  identical-tree packets (trees >= {thr:2d} rows whole, rest per row): relay ops {r} "
            f"({100 * r / relay_copies:.0f}% of today), total {r + gathers} ({100 * (r + gathers) / base:.0f}%)"
        )
    print(
        f"  ideal subtree packets merged across owners (bound): relay ops {sub_relay} "
        f"({100 * sub_relay / relay_copies:.0f}%), total {sub_relay + gathers} ({100 * (sub_relay + gathers) / base:.0f}%)"
    )


if __name__ == "__main__":
    for L in [int(x) for x in sys.argv[1].split(",")]:
        analyse(L)
