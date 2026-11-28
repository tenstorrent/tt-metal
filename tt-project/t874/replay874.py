#!/usr/bin/env python3
"""t874: replay a Sol mask dump through the sparse ring balance plan (a Python port of
sparse_ring_balance_plan.hpp at main d149eaae9a9c) and through the compute kernel's step structure
(sparse_ring_streaming.hpp: passes, pieces, pairs, member tables, step groups, pooled steps).

10 s shape of #840's profile: 8 shards x 9600 rows, 14 heads, 150 Q blocks, 110 cores, pooled route, pair steps on
4 K/V pages. Counts only: no device, no timing here (fit874.py sets them beside the profile).

  replay874.py <mask.npz> <out.pkl> [cap=24] [ring=1]
"""
import pickle
import sys

import numpy as np

BLOCK, ROWS, LOGICAL_N = 64, 9600, 73419
S, H, NB = 8, 14, 150
CORES, UNITS = 110, H * NB
KPB, NPIECE, PAGES = 4, 38, 4  # blocks a K/V piece, pieces a shard, K/V CB entries
QK_TILES = 64  # member widths of one step group: Sq_chunk_t 2 x width <= kQkCap 128
POOL_CHUNKS, POOL_GROUP = 5, 8  # pooled K/V chunks a pass and head; members a pooled step group (8 tiles each)
UNIT_COST, MAX_UNIT_COST = 24 + 30, 4095  # kUnitCost + div_up(mask_blocks 1280 x 3, 128) on the pooled route
PASSES = 2
POOL_FIRST = True  # a pass pops its pooled K/V chunks before its pieces (False: after)
LIVE = [NPIECE] * 7 + [25]  # live pieces of a source shard (shard 7: 97 full blocks + 11 tokens)
FULL = [NPIECE - 1] * 7 + [24]  # pieces below this hold all 8 tiles (pairable)


class Split:
    def __init__(self, units=UNITS, cores=CORES, q=NB):
        self.units, self.cores, self.q = units, cores, q
        self.base, self.extra = units // cores, units % cores

    def count(self, i):
        return self.base + (1 if i < self.extra else 0)

    def start(self, i):
        return i * self.base + min(i, self.extra)

    def core_of(self, f):
        long_units = self.extra * (self.base + 1)
        return f // (self.base + 1) if f < long_units else self.extra + (f - long_units) // self.base

    def one_head(self, i):
        return self.start(i) // self.q == (self.start(i) + self.count(i) - 1) // self.q


SPLIT = Split()


def heaviest_first(keys):
    return sorted(range(len(keys)), key=lambda i: -keys[i])  # stable, like the kernel's radix sort


def place_swaps(row, loads):
    """row[r][b] row-block costs, loads[r] (changed in place) -> partners[r][b] = (device, block) or None."""
    D, q, sw = len(loads), NB, NB
    order = [heaviest_first(row[r][:sw]) for r in range(D)]
    partners = [[None] * q for _ in range(D)]
    moved = [[False] * q for _ in range(D)]
    heads, tails, total = [0] * D, [sw] * D, sum(loads)
    for _ in range(D * sw):
        hi = lo = 0
        for r in range(1, D):
            if loads[r] > loads[hi]:
                hi = r
            if loads[r] < loads[lo]:
                lo = r
        if hi == lo or 32 * D * loads[hi] <= 33 * total:
            break
        oh, ol = order[hi], order[lo]
        while heads[hi] < sw and moved[hi][oh[heads[hi]]]:
            heads[hi] += 1
        while tails[lo] > 0 and moved[lo][ol[tails[lo] - 1]]:
            tails[lo] -= 1
        if heads[hi] == sw or tails[lo] == 0:
            break
        b_lo = ol[tails[lo] - 1]
        c_lo, b_hi, seen, j = row[lo][b_lo], None, 0, heads[hi]
        while j < sw and seen < 16:
            b = oh[j]
            j += 1
            if moved[hi][b]:
                continue
            seen += 1
            c = row[hi][b]
            if c <= c_lo:
                break
            if loads[lo] + (c - c_lo) < loads[hi]:
                b_hi = b
                break
        if b_hi is None:
            break
        gain = row[hi][b_hi] - c_lo
        if 4 * gain * D * q < total:
            break
        partners[hi][b_hi], partners[lo][b_lo] = (lo, b_lo), (hi, b_hi)
        moved[hi][b_hi] = moved[lo][b_lo] = True
        loads[hi] -= gain
        loads[lo] += gain
    return partners


CLOSED = 1 << 40
END = -1


def deal(cost, n_bins, lo, hi, load):
    n = len(cost)
    count = [0] * n_bins
    key = [load[b] if hi[b] > 0 else CLOSED for b in range(n_bins)]
    short, must, bins = sum(lo), False, [0] * n
    for k in range(n):
        if not must and n - k <= short:
            must = True
            key = [load[b] if count[b] < lo[b] else CLOSED for b in range(n_bins)]
        best = 0
        for b in range(1, n_bins):
            if key[b] < key[best]:
                best = b
        if count[best] < lo[best]:
            short -= 1
        count[best] += 1
        load[best] += cost[k]
        bins[k] = best
        key[best] = load[best] if count[best] < (lo[best] if must else hi[best]) else CLOSED
    return bins, count


def improve(cost, bins, n_bins, lo, hi, load, count):
    n = len(cost)
    first, nxt = [END] * n_bins, [END] * n
    for k in range(n - 1, -1, -1):
        nxt[k] = first[bins[k]]
        first[bins[k]] = k
    for _ in range(8):
        big = 0
        for b in range(1, n_bins):
            if load[b] > load[big]:
                big = b
        best = [0, END, END]  # gain, u, v
        small, tried = None, 0
        while tried + 1 < n_bins and best[0] == 0:
            tried += 1
            nxt_small = None
            for b in range(n_bins):
                after = small is None or load[b] > load[small] or (load[b] == load[small] and b > small)
                if b != big and after and (nxt_small is None or load[b] < load[nxt_small]):
                    nxt_small = b
            if nxt_small is None or load[nxt_small] >= load[big]:
                break
            small = nxt_small
            gap = load[big] - load[small]

            def consider(u, v):
                cv = cost[v] if v != END else 0
                if cost[u] > cv and cost[u] - cv < gap:
                    d = cost[u] - cv
                    g = min(d, gap - d)
                    if g > best[0]:
                        best[:] = [g, u, v]

            can_move = count[big] > lo[big] and count[small] < hi[small]
            j, above, u = first[small], END, first[big]
            while u != END:
                if can_move:
                    consider(u, END)
                target = cost[u] - gap // 2 if cost[u] > gap // 2 else 0
                while j != END and cost[j] > target:
                    above = j
                    j = nxt[j]
                if above != END:
                    consider(u, above)
                if j != END:
                    consider(u, j)
                u = nxt[u]
        if best[0] == 0:
            break
        _, bu, bv = best
        d = cost[bu] - (cost[bv] if bv != END else 0)
        load[big] -= d
        load[small] += d
        bins[bu] = small
        if bv != END:
            bins[bv] = big
        else:
            count[big] -= 1
            count[small] += 1
        last = {big: END, small: END}
        first[big] = first[small] = END
        for k in range(n):
            b = bins[k]
            if b in last:
                if last[b] == END:
                    first[b] = k
                else:
                    nxt[last[b]] = k
                last[b] = k
        for b in last:
            if last[b] != END:
                nxt[last[b]] = END


def plan_tables(costs, imported, cap, passes=PASSES):
    """-> tables[core] = [(flat unit, imported)], "static" or "planned"."""
    sp = SPLIT
    loads = [sum(costs[sp.start(i) : sp.start(i) + sp.count(i)]) for i in range(CORES)]
    static_max, total, biggest = max(loads), sum(loads), max(costs)

    def static():
        return [[(f, imported[f % NB]) for f in range(sp.start(i), sp.start(i) + sp.count(i))] for i in range(CORES)]

    active = min(UNITS, CORES)
    bound = max((total + active - 1) // active, biggest)
    if 5 * static_max <= 6 * bound:
        return static(), "static"
    core_load, core_units = [0] * CORES, [0] * CORES
    tables, ranked = [[] for _ in range(CORES)], {}
    for sweep in (0, 1):
        for h in range(H):
            f0 = h * NB
            first = sp.core_of(f0)
            n_bins = sp.core_of(f0 + NB - 1) - first + 1
            count = [0] * n_bins
            if sweep == 0:
                c = costs[f0 : f0 + NB]
                unit = heaviest_first(c)
                cost, bins = [c[u] for u in unit], None
            else:
                unit, bins, cost = ranked[h]
                for b in bins:
                    count[b] += 1
            lo, hi, load = [], [], []
            for b in range(n_bins):
                i = first + b
                core_units[i] -= count[b]
                a, e = max(sp.start(i), f0), min(sp.start(i) + sp.count(i), f0 + NB)
                one = sp.one_head(i)
                lo.append(passes if one else 0)
                hi.append(cap if one else (e - a if sweep == 0 else cap - core_units[i]))
                load.append(core_load[i])
            if sweep == 0:
                bins, count = deal(cost, n_bins, lo, hi, load)
            improve(cost, bins, n_bins, lo, hi, load, count)
            for b in range(n_bins):
                core_load[first + b] = load[b]
                core_units[first + b] += count[b]
            if sweep == 0:
                ranked[h] = (unit, bins, cost)
                continue
            where = {unit[k]: bins[k] for k in range(NB)}
            for u in range(NB):
                tables[first + where[u]].append((f0 + u, imported[u]))
    if static_max <= max(core_load):
        return static(), "static"
    return tables, "planned"


def load_mask(path):
    """-> t5 [device, head, Q block, source shard, K block]: tiles of a kept block's real tokens (0, 1 or 2)."""
    m = np.load(path)["mask"].astype(bool)
    assert m.shape == (S, H, NB, S * NB), m.shape
    start = np.arange(S)[:, None] * ROWS + np.arange(NB)[None, :] * BLOCK
    tiles = (np.clip(LOGICAL_N - start, 0, BLOCK) + 31) // 32
    return (m.reshape(S, H, NB, S, NB) * tiles[None, None, None]).astype(np.uint8)


def piece_sums(t5):
    pad = np.zeros(t5.shape[:-1] + (NPIECE * KPB,), np.uint8)
    pad[..., :NB] = t5
    return pad.reshape(t5.shape[:-1] + (NPIECE, KPB)).sum(-1).astype(np.int16)  # [.., shard, piece] tiles


def ring_order(s, ring):
    step = ring[s] if isinstance(ring, (list, tuple)) else ring
    return [(s + step * j) % S for j in range(S)]


def pair_calls(pieces_by_shard, kv_pos):
    """[(r, [piece..])] in ring order -> calls [(r, k0, k1 or -1)], kv_pos after."""
    calls = []
    for r, ks in pieces_by_shard:
        idx = 0
        while idx < len(ks):
            pair = idx + 1 < len(ks) and ks[idx] < FULL[r] and ks[idx + 1] < FULL[r] and kv_pos + 2 <= PAGES
            calls.append((r, ks[idx], ks[idx + 1] if pair else -1))
            n = 2 if pair else 1
            kv_pos = (kv_pos + n) % PAGES
            idx += n
    return calls, kv_pos


def groups_of(W):
    """W [units, calls] member widths -> per call: step groups, members, tiles."""
    Ws = np.sort(W, axis=0)
    members, tiles = (W > 0).sum(0), W.sum(0)
    groups, acc = (tiles > 0).astype(np.int32), np.zeros(W.shape[1], np.int32)
    for u in range(Ws.shape[0]):
        w = Ws[u]
        over = (acc + w > QK_TILES) & (w > 0)
        groups += over
        acc = np.where(over, w, acc + w)
    return groups, members, tiles


def widths(P, calls):
    """P [units, shard, piece] -> W [units, calls]."""
    r = np.array([c[0] for c in calls])
    k0 = np.array([c[1] for c in calls])
    k1 = np.array([c[2] for c in calls])
    return P[:, r, k0] + np.where(k1 >= 0, P[:, r, np.maximum(k1, 0)], 0)


def core_steps(order, passes, chain):
    """One core. passes: [[(head, P [shard, piece])] per pass]; chain: it takes every live piece (a one-head core
    in its head's K/V chain). -> totals, and per pass the per-call arrays (groups, members, tiles, pieces)."""
    kv_pos, tot, per_pass = 0, dict(calls=0, groups=0, members=0, tiles=0, pops=0, pool_steps=0, pool_members=0, scan=0), []
    for units in passes:
        heads = sorted({h for h, _ in units})
        for h in heads:
            n_p = sum(1 for hh, _ in units if hh == h)
            tot["pool_steps"] += POOL_CHUNKS * -(-n_p // POOL_GROUP)
            tot["pool_members"] += POOL_CHUNKS * n_p
            tot["pops"] += POOL_CHUNKS
            if POOL_FIRST:
                kv_pos = (kv_pos + POOL_CHUNKS) % PAGES
        by_head = {h: np.stack([p for hh, p in units if hh == h]) for h in heads}
        if len(heads) == 1:
            P = by_head[heads[0]]
            used = P.sum(0) > 0
            ks = [(r, [k for k in range(LIVE[r]) if chain or used[r, k]]) for r in order]
            calls, kv_pos = pair_calls(ks, kv_pos)
            g, m, t = groups_of(widths(P, calls)) if calls else (np.zeros(0, int),) * 3
            n = np.array([1 + (c[2] >= 0) for c in calls])
            tot["scan"] += len(units) * int(n.sum())
        else:
            g, m, t, n = [], [], [], []
            for r in order:
                for k in range(LIVE[r]):
                    for h in heads:
                        w = by_head[h][:, r, k]
                        if w.any():
                            gg, mm, tt = groups_of(w[:, None])
                            g.append(gg[0]), m.append(mm[0]), t.append(tt[0]), n.append(1)
                            kv_pos = (kv_pos + 1) % PAGES
                            tot["scan"] += len(w)
            g, m, t, n = (np.array(x, int) for x in (g, m, t, n))
        if not POOL_FIRST:
            kv_pos = (kv_pos + POOL_CHUNKS * len(heads)) % PAGES
        tot["calls"] += len(g)
        tot["groups"] += int(g.sum())
        tot["members"] += int(m.sum())
        tot["tiles"] += int(t.sum())
        tot["pops"] += int(n.sum())
        per_pass.append((g.astype(np.int16), m.astype(np.int16), t.astype(np.int16), n.astype(np.int8)))
    return tot, per_pass


def unit_costs(t5):
    return np.minimum((t5 > 0).sum((3, 4)) + UNIT_COST, MAX_UNIT_COST)  # [device, head, Q block]


def plan_all(t5, cap, swap=True, cost=None):
    """-> partners[s][b], tables[s][core] = [(f, imported)], kind[s]."""
    cost = unit_costs(t5) if cost is None else cost
    row = cost.sum(1)
    loads = [int(x) for x in row.sum(1)]
    rows = [[int(x) for x in row[s]] for s in range(S)]
    partners = place_swaps(rows, loads) if swap else [[None] * NB for _ in range(S)]
    tables, kinds = [], []
    for s in range(S):
        c = []
        for h in range(H):
            for b in range(NB):
                p = partners[s][b]
                c.append(int(cost[p[0], h, p[1]] if p else cost[s, h, b]))
        t, kind = plan_tables(c, [partners[s][b] is not None for b in range(NB)], cap)
        tables.append(t)
        kinds.append(kind)
    return partners, tables, kinds


def split_passes(entries):
    n = len(entries)
    return [entries[p * n // PASSES : (p + 1) * n // PASSES] for p in range(PASSES)]


RING = [-1] * 4 + [1] * 4  # the direction that fits #840's per-core step counts best (check874.py)


def replay(t5, cap=24, ring=RING, swap=True, tables=None, partners=None, cost=None):
    """-> {"partners", "kinds", "dev": [per device: [per core: {"tot", "per_pass", "chain", "units", "blocks"}]]}."""
    P5 = piece_sums(t5)
    if tables is None:
        partners, tables, kinds = plan_all(t5, cap, swap, cost)
    else:
        kinds = ["given"] * S
    out = []
    for s in range(S):
        order, cores = ring_order(s, ring), []
        for i in range(CORES):
            passes, blocks = [], 0
            for part in split_passes(tables[s][i]):
                units = []
                for f, imp in part:
                    h, b = divmod(f, NB)
                    d, bb = partners[s][b] if imp else (s, b)
                    units.append((h, P5[d, h, bb]))
                    blocks += int((t5[d, h, bb] > 0).sum())
                passes.append(units)
            chain = SPLIT.one_head(i)
            tot, per_pass = core_steps(order, passes, chain)
            cores.append(dict(tot=tot, per_pass=per_pass if chain else None, chain=chain, units=[len(p) for p in passes], blocks=blocks, imported=sum(imp for _, imp in tables[s][i])))  # fmt: skip
        out.append(cores)
    return dict(partners=partners, kinds=kinds, dev=out, tables=tables)


if __name__ == "__main__":
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    ring = int(sys.argv[4]) if len(sys.argv) > 4 else RING
    POOL_FIRST = len(sys.argv) <= 5 or sys.argv[5] != "after"
    res = replay(load_mask(sys.argv[1]), cap, ring)
    pickle.dump(res, open(sys.argv[2], "wb"))
    for s in range(S):
        c = res["dev"][s]
        steps = [x["tot"]["groups"] + x["tot"]["pool_steps"] for x in c]
        print(s, res["kinds"][s], "swapped", sum(p is not None for p in res["partners"][s]), "steps mean %.1f" % np.mean(steps), "calls mean %.1f" % np.mean([x["tot"]["calls"] for x in c]), "pops mean %.1f" % np.mean([x["tot"]["pops"] for x in c]))  # fmt: skip
        print("   ", " ".join("%d/%d/%d" % (x["tot"]["calls"], st, x["tot"]["pops"]) for x, st in list(zip(c, steps))[:16]))
