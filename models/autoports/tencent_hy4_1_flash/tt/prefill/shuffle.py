"""Layouts of prefill's stages and the shuffles between them (kernels p_s_*).

A layout maps (tile row r of the chunk, tile column k) to (core index, byte offset); core index = y * 11 + x. A shuffle is a list
of runs per source chip; `tables` turns it into one table per chip and core. Chip q owns tile rows q * R / 4 .. of the residual."""
import os

import numpy as np

COLS, ROWS = 11, 10
PKT = int(os.environ.get("P_PKT", 4096))  # the fabric's largest payload has to be at least this
LANES = ((5, 0), (6, 0), (4, 0), (7, 0))  # link 0 and 1 to the right, link 0 and 1 to the left
PAGE = 16384
T8, T16 = 1088, 2048  # bytes of a bfp8 and a bf16 tile


def packet(tile):
    """bytes in a packet of the fabric for tiles of this size: 4352, its default limit, holds four of bfp8"""
    return max(PKT, 4 * T8) if tile == T8 else PKT


def per(R):
    return -(-R // COLS)


def mm_home(R, kb, off, tile=2048):
    """a matmul's inputs: step k // kb on grid row (k // kb) % 10"""
    p = per(R)

    def at(r, k):
        x, s = r // p, k // kb
        return s % ROWS * COLS + x, off + (s // ROWS * min(p, R - x * p) * kb + r % p * kb + k % kb) * tile

    return at


def mm_out(R, plan, cols, seg, off, tile=2048):
    """a matmul's outputs: tile column k = HF outputs 32 k.. of `seg`"""
    p, where = per(R), {}
    for y, (_, c, _) in enumerate(plan):
        for j, (s, hf) in enumerate(c):
            if s == seg:
                where[hf // 32] = (y, j)

    def at(r, k):
        y, j = where[k]
        return y * COLS + r // p, off + (r % p * cols + j) * tile

    return at


def groups(R):
    """boundary: (cores of each of this chip's R / 4 tile rows, root first; hidden tiles per core)"""
    rows = R // 4
    if rows == 1:
        return [[y * COLS + x for y in range(3) for x in range(8)]], 4
    if rows == 4:  # 2 x 2 blocks of 5 x 5 cores, 24 used
        return [[(5 * b + j // 5) * COLS + 5 * a + j % 5 for j in range(24)] for b in range(2) for a in range(2)], 4
    if rows == 16:  # 5 columns of 2 x 3 blocks, 3 high; the 16th from the last column
        g = [[(3 * b + j // 2) * COLS + 2 * a + j % 2 for j in range(6)] for b in range(3) for a in range(5)]
        return g + [[j * COLS + 10 for j in range(6)]], 16
    raise ValueError(R)


def boundary(R, off, tile=2048, part=False):
    """tiles [n] per core; with part: [4 chips][n], the chip the sum comes from first"""
    g, n = groups(R)

    def at(r, k, src=0):
        return g[r % (R // 4)][k // n], off + (k % n + (src * n if part else 0)) * tile

    return at


def merge(tiles, tile):
    """[(source core, offset, destination core, offset, hops)] -> runs of at most a packet, contiguous on both sides"""
    out, most = [], packet(tile)
    for t in sorted(tiles):
        if out:
            a = out[-1]
            if a[0] == t[0] and a[2] == t[2] and a[4] == t[4] and a[1] + a[5] == t[1] and a[3] + a[5] == t[3] and a[5] + tile <= most:
                a[5] += tile
                continue
        out.append([*t, tile])
    return out


ALL = -1


def to_owner(R, K, src, dst, tile=2048):
    """partial sums of every chip to the chip that owns the rows: runs per source chip, hops 0..3 to the right"""
    q = lambda r: r // (R // 4)
    return [merge([(*src(r, k), *dst(r, k, c), (q(r) - c) % 4) for r in range(R) for k in range(K)], tile) for c in range(4)]


def to_all(R, K, src, dst, tile=2048):
    """the owner's rows to every chip"""
    out = []
    for c in range(4):
        t = [(*src(r, k), *dst(r, k)) for r in range(c * R // 4, (c + 1) * R // 4) for k in range(K)]
        out.append(merge([(*a, 0) for a in t], tile) + merge([(*a, ALL) for a in t], tile))
    return out


SIGNAL, MORE = 1 << 24, 1 << 25


def packets(runs, most=PKT):
    """runs for the links -> lists of runs that travel in one packet: together contiguous at the destination, from any source cores"""
    out = []
    for r in sorted(runs, key=lambda a: (a[2], a[4], a[3])):
        a = out[-1] if out else None
        if a and (a[-1][2], a[-1][4], a[-1][3] + a[-1][5]) == (r[2], r[4], r[3]) and sum(b[5] for b in a) + r[5] <= most:
            a.append(r)
        else:
            out.append([r])
    at = {id(r): i for i, r in enumerate(runs)}
    return sorted(out, key=lambda a: (a[0][1] // most, a[0][0], a[0][4], at[id(a[0])]))  # mixes sources, destinations and directions


def tables(runs, xy, lanes=LANES, most=PKT):
    """most: bytes in a packet. uint32 [4 chips, 110 cores, pages * PAGE / 4]: lane runs, local runs, signals this core gets, -; then 4 words per run;
    MORE: the next run goes on in the same packet.
    Only a lane's last packet to a core counts there (SIGNAL): the router behind the link then waits until all it wrote before has
    arrived, and lets nothing through meanwhile. With every packet counted that wait was most of a shuffle's time."""
    lane, index = [y * COLS + x for x, y in lanes], {x | y << 8: i for i, (x, y) in enumerate(xy)}
    lists = [[[[], [], 0] for _ in range(110)] for _ in range(4)]
    for c in range(4):
        load = [[0, 0], [0, 0]]  # bytes x hops per direction and link
        word = lambda s, so, to, do: [xy[s][0] | xy[s][1] << 8 | xy[to][0] << 16 | xy[to][1] << 24, so // 64 | do // 64 << 16]
        assert all(r[1] % 64 == 0 and r[3] % 64 == 0 for r in runs[c])
        for s, so, to, do, hop, size in sorted((r for r in runs[c] if r[4] == 0), key=lambda a: (a[1] // most, a[0])):
            lists[c][to][1].append(word(s, so, to, do) + [size, 0])
        # routes: (direction 0 right, 1 left; range | first hop << 4; hops travelled). To all: two hops one way, one the other
        ways = {1: [[(0, 0x11, 1)]], 3: [[(1, 0x11, 1)]], 2: [[(0, 0x21, 2)], [(1, 0x21, 2)]], ALL: [[(0, 0x12, 2), (1, 0x11, 1)], [(1, 0x12, 2), (0, 0x11, 1)]]}
        pkts, choice = packets([r for r in runs[c] if r[4]], most), {}
        for k in sorted(range(len(pkts)), key=lambda k: len(ways[pkts[k][0][4]])):  # the emptiest links; first what can only go one way
            size = sum(r[5] for r in pkts[k])
            after = lambda way, i: sorted((load[d][i] + size * h for d, _, h in way), reverse=True)
            choice[k] = way, i = min(((w, i) for w in ways[pkts[k][0][4]] for i in range(2)), key=lambda a: after(*a))
            for d, _, h in way:
                load[d][i] += size * h
        for k, pkt in enumerate(pkts):
            way, i = choice[k]
            for d, route, _ in way:
                lists[c][lane[i + 2 * d]][0] += [word(*r[:4]) + [r[5] | route << 16 | MORE * (r is not pkt[-1]), 0] for r in pkt]
        for d in range(2):
            for i in range(2):
                seen = set()
                for w in reversed(lists[c][lane[i + 2 * d]][0]):
                    route = w[2] >> 16
                    first, count = route >> 4, route & 15
                    at = {((c + (h if d == 0 else -h)) % 4, w[0] >> 16) for h in range(first, first + count)}
                    if at - seen and not w[2] & MORE:
                        w[2] |= SIGNAL
                        for q, xy2 in at:
                            lists[q][index[xy2]][2] += 1
                    seen |= at
    words = max(4 + 4 * (len(a) + len(b)) for ch in lists for a, b, _ in ch)
    pages = -(-words * 4 // PAGE)
    t = np.zeros((4, 110, pages * PAGE // 4), np.uint32)
    for c in range(4):
        for i, (a, b, n) in enumerate(lists[c]):
            v = np.array([[len(a), len(b), n, 0]] + a + b, np.uint32).reshape(-1)
            t[c, i, : v.size] = v
    return t


def packed(t):
    """tables() -> ([4 chips, pages, PAGE] uint8, {core index: (page, byte offset in it, bytes)}): each core's words only, small ones share pages"""
    b = t.view(np.uint32).reshape(4, 110, -1)
    size = [int(max(-(-(4 + 4 * (b[c, i, 0] + b[c, i, 1])) * 4 // 64) * 64 for c in range(4))) for i in range(110)]
    where, page, at = {}, 0, 0
    for i in sorted(range(110), key=lambda i: -size[i]):
        if at and at + size[i] > PAGE:
            page, at = page + 1, 0
        where[i] = (page, at, size[i])
        page, at = page + (at + size[i]) // PAGE, (at + size[i]) % PAGE
    out = np.zeros((4, page + (at > 0), PAGE), np.uint8)
    for i, (p, o, n) in where.items():
        out.reshape(4, -1)[:, p * PAGE + o : p * PAGE + o + n] = np.ascontiguousarray(b[:, i, : n // 4]).view(np.uint8)
    return out, where
