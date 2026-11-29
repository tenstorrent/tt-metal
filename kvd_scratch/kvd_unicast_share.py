"""Host-only: GLM-5.3 sparse_kv_dispatch traffic on 8x4 torus XY, single-destination rows vs multicast trees.

Routing = tests/nightly/blackhole/sdpa/kvd2d_routing.py (the kernels' rule). Owner = (g // 160) % 32 (sp_axis 0),
chip i at (i // 4, i % 4). Link of a row: v2 / KVD_ABL_ROW_LANE hash lane_of(row, 2) (bit 21 of row * Knuth); v3
default picks it per planner (not modelled: ~even split), so per-link numbers use the hash and the pair numbers / 2.
"""
import sys
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, "/home/pjosipovic/tt-metal-worktrees/kvd-strip/tests/nightly/blackhole/sdpa")
import kvd2d_routing as K  # noqa: E402

K.span = lru_cache(maxsize=None)(K.span)
from kvd2d_routing import Routing, hbit  # noqa: E402

T = "/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/glm53-1020k-last5120/dsa"
START, STRIPE, TOPK, R, C, N = 1039360, 160, 2048, 8, 4, 32
MAX_ROWS = START + N * STRIPE
ROW_B, PAIR_BW, LINK_BW = 704, 50e9, 25e9
rt = Routing(R, C, True, True)
us_pair = lambda rows: rows * ROW_B / PAIR_BW * 1e6
us_link = lambda rows: rows * ROW_B / LINK_BW * 1e6


def direction(a, b):
    (r0, c0), (r1, c1) = a, b
    if r0 == r1:
        return 0 if (c1 - c0) % C == 1 else 1
    return 2 if (r1 - r0) % R == 1 else 3


def dor(o, d):
    """Fabric DOR unicast (KV_DISPATCH_2D_PLAN 10.10): rows (Y) first, then columns (X), shortest way, half-ring ties
    by the source coordinate's parity (rows: even -> row - 1; cols: even -> col + 1)."""
    (r0, c0), (r1, c1) = divmod(o, C), divmod(d, C)
    edges = []
    f = (r1 - r0) % R
    if f:
        s = 1 if f < R - f else -1 if f > R - f else (-1 if r0 % 2 == 0 else 1)
        r = r0
        while r != r1:
            edges.append(((r, c0), ((r + s) % R, c0)))
            r = (r + s) % R
    f = (c1 - c0) % C
    if f:
        s = 1 if f < C - f else -1 if f > C - f else (1 if c0 % 2 == 0 else -1)
        c = c0
        while c != c1:
            edges.append(((r1, c), (r1, (c + s) % C)))
            c = (c + s) % C
    return edges


def analyse(layer):
    nat = next(iter(load_file(f"{T}/dsa_topk_indices_layer_{layer}/rows_00000000_00005120.safetensors").values()))
    nat = nat.astype(np.int64).reshape(N, STRIPE * TOPK)
    masks = np.zeros(MAX_ROWS, dtype=np.int64)
    for i in range(N):
        u = np.unique(nat[i])
        u = u[(u >= 0) & (u < MAX_ROWS)]
        masks[u] |= 1 << i
    g = np.nonzero(masks)[0]
    o = (g // STRIPE) % N
    m = masks[g] & ~(np.int64(1) << o)
    keep = m != 0
    g, o, m = g[keep], o[keep], m[keep]
    h = (g * K.KNUTH) & 0xFFFFFFFF
    tie, obit, link = (h >> 30) & 1, (h >> 31) & 1, (h >> 21) & 1
    key = np.stack([o, m, tie, obit, link])
    uk, cnt = np.unique(key, axis=1, return_counts=True)

    pc = np.array([bin(x).count("1") for x in range(1 << 16)], dtype=np.int64)
    fan = pc[m & 0xFFFF] + pc[(m >> 16) & 0xFFFF]
    nrows, ncopies = len(g), int(fan.sum())
    single = fan == 1

    pair_now, link_now = Counter(), Counter()  # tree routing as today
    pair_dor, link_dor = Counter(), Counter()  # single-dest rows as fabric DOR unicast, rest tree
    edges_tot = relay_tot = 0  # link-row copies (= landings), copies leaving a non-owner chip (= forwards)
    hop_hist = Counter()
    s_inter_land = s_relay = 0  # single-dest multi-hop: intermediate landings / forwards
    for (oo, mm, tb, ob, lb), n in zip(uk.T.tolist(), cnt.tolist()):
        # a row with these hash bits: any g with the same tie/order bits routes the same way
        gg = (tb << 30) | (ob << 31)
        gg = (gg * pow(K.KNUTH, -1, 1 << 32)) & 0xFFFFFFFF  # a row index whose hash has these bits
        assert hbit(gg, 30) == tb and hbit(gg, 31) == ob
        order = rt.order_of(oo, mm, gg)
        edges, depth = rt.tree(oo, mm, order, gg)
        ownc = divmod(oo, C)
        nrelay = sum(1 for a, _ in edges if a != ownc)
        edges_tot += n * len(edges)
        relay_tot += n * nrelay
        for a, b in edges:
            d = direction(a, b)
            pair_now[(a, d)] += n
            link_now[(a, d, lb)] += n
        if mm & (mm - 1) == 0:
            hop_hist[len(edges)] += n
            s_inter_land += n * (len(edges) - 1)
            s_relay += n * nrelay
            ue = dor(oo, mm.bit_length() - 1)
            assert len(ue) == len(edges)
        else:
            ue = edges
        for a, b in ue:
            d = direction(a, b)
            pair_dor[(a, d)] += n
            link_dor[(a, d, lb)] += n
    npairs, nlinks = N * 4, N * 4 * 2

    def stats(cn, n):
        v = np.array(list(cn.values()) + [0] * (n - len(cn)))
        return v.max(), v.mean(), v.max() / v.mean()

    print(f"=== GLM L{layer}: {nrows} (owner,row) with a remote destination; {ncopies} destination copies")
    print(
        f"  single-dest rows {single.sum()} ({100 * single.mean():.1f}% of rows, "
        f"{100 * single.sum() / ncopies:.1f}% of dest copies); multi-dest rows {(~single).sum()} "
        f"(fan-out mean {fan[~single].mean():.2f}, max {fan.max()})"
    )
    fh = Counter(fan.tolist())
    print("  fan-out hist:", {k: fh[k] for k in sorted(fh)})
    tot1 = sum(hop_hist.values())
    print(
        "  single-dest hop distance:", {k: f"{hop_hist[k]} ({100 * hop_hist[k] / tot1:.1f}%)" for k in sorted(hop_hist)}
    )
    print(
        f"  link-row copies (= landings) {edges_tot} ({edges_tot * ROW_B / 1e9:.3f} GB); forwards (edges from a "
        f"non-owner) {relay_tot} ({relay_tot * ROW_B / 1e9:.3f} GB)"
    )
    print(
        f"  single-dest multi-hop: intermediate landings = forwards = {s_inter_land} rows "
        f"({s_inter_land * ROW_B / 1e6:.1f} MB) -> {100 * s_relay / relay_tot:.1f}% of forwards, "
        f"{100 * s_inter_land / edges_tot:.1f}% of all landings; their final landings {sum(hop_hist.values())} "
        f"({100 * tot1 / edges_tot:.1f}% of landings) would land straight from the router"
    )
    for name, pc_, lc_ in (("tree (today)", pair_now, link_now), ("single->DOR unicast", pair_dor, link_dor)):
        pm, pmean, pr = stats(pc_, npairs)
        lm, lmean, lr = stats(lc_, nlinks)
        tot = sum(pc_.values())
        print(
            f"  [{name}] pair (chip,dir) rows: max {pm} mean {pmean:.0f} max/mean {pr:.2f} -> {us_pair(pm):.0f} us; "
            f"link (hash): max {lm} mean {lmean:.0f} max/mean {lr:.2f} -> {us_link(lm):.0f} us; "
            f"balanced bound {tot} link-rows / {nlinks} links -> {us_link(tot / nlinks):.0f} us"
        )
        top = sorted(pc_.items(), key=lambda kv: -kv[1])[:3]
        print("     busiest pairs ((r,c),dir:rows):", [(k[0], k[1], v) for k, v in top])
    # per-chip view: landings and forwards on the busiest chip (unified cores' work)
    return


if __name__ == "__main__":
    for L in [int(x) for x in sys.argv[1].split(",")]:
        analyse(L)
