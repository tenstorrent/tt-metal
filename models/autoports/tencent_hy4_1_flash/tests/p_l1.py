"""Prefill's L1 traffic on the host, no boards: every program of the chain at each chunk size, with the cores, arguments, defines and
tables it is really built with (a stand-in for ttnn records them), turned into accesses by one model per kernel (written by hand from
the kernels, below and in p_l1_att.py). Checked:
  a  two accesses of one program to the same bytes, one of them a write, without a wait between them that the model names
  b  every read finds what it expects (label of the last writer, written since this program ran last; zeros where zeros are needed),
     through chunks of changing size, with anything left in L1 by decode in front of an arena load
  c  multicasts and clears are written on every core of their rectangle, so b sees what they hit
  d  circular buffers with an address: their whole range counts as written by their producer
  e  no two multicasts of a program share a router on one NoC without an order in time (the rule: p_mc.hpp). An order is a turn that the
     model names (token, acknowledgements), or `receipt`: every shared router's core takes part in both, and joins the second only when it
     has all of the first. A kernel whose number of multicast calls is not the modelled one is a finding too: then look at its model
  python -m ...tests.p_l1 [all] [sizes ...]       all: 42 layers instead of 10 that have every kind of neighbours
An access: kind R, W, Z (clears), A (adds, keeps what is there); label; ranges (chip, core, offset, bytes); phases (first, last): accesses
of a program are ordered if one's last phase lies before the other's first; sync: accesses with the same name are ordered by a protocol
(circular buffer, flag per slot, counter); own: by the kernel's own core and one RISC, in the order of its code."""
import collections, itertools, os, re, sys
from unittest.mock import MagicMock

import numpy as np

UNIT = 16
GRID = [(x, y) for y in range(10) for x in range(11)]
ALL4 = range(4)


# ---- the stand-in
class Any:
    def __init__(self, **k):
        self.__dict__.update(k)


SIZE = {"float32": 4096, "bfloat16": 2048, "bfloat8_b": 1088, "bfloat4_b": 576, "uint32": 4096}


BUFS = {}


class Buf:
    """a DRAM tensor; keeps its contents if they are small"""

    made = 0

    def __init__(self, a=None):
        Buf.made += 1
        self.addr = Buf.made << 40
        BUFS[self.addr] = self
        self.a = np.asarray(a) if a is not None else None
        self.shape = np.shape(a)

    def buffer_address(self):
        return self.addr


class Tile:
    def __init__(self, s=(32, 32)):
        self.s = tuple(s)

    def get_tile_size(self, f):
        n = self.s[0] * self.s[1]
        return SIZE[f] * n // 1024 + (64 if f == "bfloat8_b" and n < 1024 else 0) * 0


def fake_ttnn():
    t = MagicMock()
    for f in SIZE:
        setattr(t, f, f)
    t.Tile = Tile
    t.ProgramDescriptor = lambda kernels=(), semaphores=(), cbs=(): Any(kernels=list(kernels), cbs=list(cbs))
    t.cb_descriptor_from_sharded_tensor = lambda i, l1, address_offset=0, total_size=0, core_ranges=None: Any(i=i, off=address_offset, size=total_size, cores=core_ranges)
    t.CBFormatDescriptor = lambda **k: Any(**k)
    t.CBDescriptor = lambda **k: Any(i=None, off=None, size=0, **k)
    t.TileDescriptor = lambda x: x
    return t


def kernel(src, cores, config, rt, common, defs=()):
    cores = [tuple(c) for c in cores]
    return Any(src=src, cores=cores, rt={tuple(k): [int(a) for a in v] for k, v in rt.items()}, common=[int(c) for c in common], d={k: str(v) for k, v in defs}, config=config)


def install():
    """puts the stand-in in place; -> modules"""
    sys.modules["ttnn"] = fake_ttnn()
    from models.autoports.tencent_hy4_1_flash.tools.probes import common

    common.noc = lambda m, c: (c[0] + 1, c[1] + 2)
    common.crs = lambda cores: [tuple(c) for c in cores]
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D

    D.noc, D.crs, D.FULL, D.kernel = common.noc, common.crs, list(GRID), kernel
    D.dram = lambda m, a, page: Buf(a)
    D.per_chip = lambda build: [build(c) for c in ALL4]
    D.connect = lambda *a, **k: None
    D.bcbs = lambda *a: []
    D.dm = lambda r, n: ("dm", r, n)
    D.compute = lambda *a, **k: ("compute",)
    return D


# ---- accesses
class Acc:
    """a, b: its places, sorted ranges [a, b) of units counted through all cores of all chips"""

    __slots__ = "kind label a b src p sync own fresh dup ea eb".split()

    def __init__(self, *v):
        for n, x in zip(self.__slots__, v):
            setattr(self, n, x)


def units(a, b):
    n = b - a
    return np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())


def without(a, b, c, d):
    """ranges [a, b) less the ranges [c, d) (sorted, disjoint)"""
    pts = np.unique(np.concatenate([a, b, c, d]))
    lo, hi = pts[:-1], pts[1:]
    inside = lambda p, q: (np.searchsorted(p, lo, "right") - np.searchsorted(q, lo, "right")) > 0
    k = inside(a, b) & ~inside(c, d)
    return lo[k], hi[k]


def common_ranges(x, y):
    """what the sorted ranges of two accesses share"""
    i, j = np.searchsorted(y.b, x.a, "right"), np.searchsorted(y.a, x.b, "left")  # ranges i .. j - 1 of y meet x's
    n = np.maximum(j - i, 0)
    if not n.any():
        return None
    m, k = np.repeat(np.arange(len(x.a)), n), units(i[n > 0], j[n > 0])
    return np.maximum(x.a[m], y.a[k]), np.minimum(x.b[m], y.b[k])


def tree(noc, at, rect):
    """the routers a multicast passes. NoC 0: right to the rectangle's first column, down it to the last row, right along each row; NoC 1:
    left, up, left. Column 11 and row 10 stand for what lies between the last worker and the first when it goes round the edge"""
    (x, y), (x0, y0, x1, y1), d = at, rect, 1 if noc == 0 else -1
    if noc:
        x0, y0, x1, y1 = x1, y1, x0, y0

    def go(a, b, n):
        out = [a]
        while out[-1] != b:
            out.append((out[-1] + d) % n)
        return out

    rows = go(y0, y1, 11)
    way = {(i, y) for i in go(x, x0, 12)} | {(x0, j) for j in go(y, y0, 11) + rows}
    return way | {(i, j) for j in rows for i in go(x0, x1, 12)}


CASTS = {"p_m_w.cpp": 4, "p_m_h.cpp": 2, "p_k_a.cpp": 4, "p_k_b.cpp": 1, "p_d3_s.cpp": 3, "p_x_work.cpp": 2}  # calls in the text, as modelled


def crossings(name, book):
    """check e"""
    out, met = [], collections.OrderedDict()
    for s in sorted(book.srcs):
        text = re.sub(r"//.*", "", open(os.path.join(os.path.dirname(__file__), "..", "tt", "kernels", s)).read())
        n = len(re.findall(r"\b(?:noc_async_write_multicast\w*|noc_semaphore_set_multicast\w*|multicast)\s*\(", text))
        if n != CASTS.get(s, 0):
            out.append(f"{name}: {s} has {n} multicast calls, the model knows {CASTS.get(s, 0)}")
        elif n and not any(c[0] == s for c in book.casts):
            out.append(f"{name}: the multicasts of {s} are not in the model")
    for a, b in itertools.combinations(book.casts, 2):
        if a[1] == b[1] and a[4] != b[4]:
            both = a[6] & b[6]
            if both and not (a[5] and b[5] and both <= a[7] & b[7]):
                met.setdefault((a[0], b[0], a[1]), []).append((GRID[a[2]], GRID[b[2]], sorted(both)[0]))
    for (s, t, noc), l in met.items():
        out.append(f"{name}: multicasts of {s} and {t} meet on NoC {noc} without an order: {len(l)} pairs of senders, first {l[0][0]} and {l[0][1]} at router {l[0][2]}")
    return out


class Book:
    """the accesses of one program"""

    def __init__(self, size, base, buf):
        self.n, self.base, self.buf, self.list, self.r = size // UNIT, base, buf, [], collections.OrderedDict()
        self.casts, self.srcs = [], set()

    def cast(self, src, noc, core, rect, turn, receipt=False):
        """a kernel's multicasts from a core to cores (x0, y0) - (x1, y1), all in one order with the others of the same `turn`"""
        x0, y0, x1, y1 = rect
        part = {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)} | {GRID[core]}
        self.casts.append((src, noc, core, rect, turn, receipt, tree(noc, GRID[core], rect), part))

    def add(self, kind, label, core, off, size, src, p=0, sync=None, own=False, fresh=True, chips=ALL4):
        """core: index in GRID; off: from the block's start; label: a name, for a read a tuple of names that are fine"""
        if size <= 0:
            return
        assert 0 <= off and off + size <= self.n * UNIT, (src, label, hex(off), hex(size))
        k = (kind, label, src, p if isinstance(p, tuple) else (p, p), sync, own, fresh, tuple(chips))
        at = core * self.n
        self.r.setdefault(k, []).append((at + off // UNIT, at - (-(off + size) // UNIT)))

    def done(self):
        by = collections.OrderedDict()
        for (*k, chips), l in self.r.items():
            v = np.array(l, np.int64)
            by.setdefault(tuple(k), []).extend(v + c * 110 * self.n for c in chips)
        for k, l in by.items():
            v = np.concatenate(l)
            v = v[np.argsort(v[:, 0], kind="stable")]
            top = np.maximum.accumulate(v[:, 1])
            dup = bool((v[1:, 0] < top[:-1]).any())
            new = np.flatnonzero(np.r_[True, v[1:, 0] > top[:-1]])  # touching ranges become one
            self.list.append(Acc(k[0], k[1], v[new, 0], top[np.r_[new[1:] - 1, len(v) - 1]], *k[2:], dup, None, None))
        # what a program reads of its own results is theirs to order (check a); the rest, ea .. eb, must be there from before
        for r in self.list:
            r.ea, r.eb = r.a, r.b
            if r.kind == "R" and r.label is None:
                r.ea = r.eb = r.a[:0]
            if r.kind == "R" and r.label:
                for w in self.list:
                    if w.kind != "R" and ("zero" if w.kind == "Z" else w.label) in r.label and w.p[0] <= r.p[1] and len(r.ea):
                        r.ea, r.eb = without(r.ea, r.eb, w.a, w.b)
        self.r = None
        return self


def where(n, a, b):
    """a readable place: cores and byte range"""
    core = a // n
    cs, chips = sorted(set(int(c) % 110 for c in core)), sorted(set(int(c) // 110 for c in core))
    return f"{int((b - a).sum()) * UNIT} bytes, chips {chips}, {len(cs)} cores {[GRID[c] for c in cs[:4]]}{'..' if len(cs) > 4 else ''}, offsets {int((a % n).min()) * UNIT:#x}-{int((b - core * n).max()) * UNIT:#x}"


def conflicts(name, book):
    """check a"""
    out = []
    for i, a in enumerate(book.list):
        if a.dup and a.kind in "WA" and not a.sync:
            out.append(f"{name}: {a.src} writes '{a.label}' twice at the same place without an order")
        for b in book.list[i + 1 :]:
            if a.kind == "R" and b.kind == "R" or a.sync and a.sync == b.sync or a.own and b.own and a.src == b.src or a.p[1] < b.p[0] or b.p[1] < a.p[0]:
                continue
            both = common_ranges(a, b)
            if both:
                out.append(f"{name}: {a.src} {a.kind} '{a.label}' and {b.src} {b.kind} '{b.label}' touch the same place without an order: {where(book.n, *both)}")
    return out


class State:
    def __init__(self, size):
        self.n, self.names, self.ids = size // UNIT, ["junk"], {"junk": 0}
        self.tag, self.when = np.zeros(440 * self.n, np.uint16), np.zeros(440 * self.n, np.int32)
        self.last, self.now, self.seen = {}, 0, collections.OrderedDict()

    def id(self, name):
        if name not in self.ids:
            self.ids[name] = len(self.names)
            self.names.append(name)
        return self.ids[name]

    def junk(self):
        self.tag[:] = 0
        self.when[:] = self.now

    def run(self, name, book, when):
        """check b, then the writes, phase by phase"""
        self.now += 1
        for p in sorted({q for a in book.list for q in a.p}):
            for a in book.list:
                if a.kind in "RA" and a.p[0] == p and len(a.ea):
                    ok = (a.label,) if isinstance(a.label, str) else a.label
                    want, k = [self.id(x) for x in ok], (name, a.src, ok)
                    u = units(a.ea, a.eb)
                    t = self.tag[u]
                    good = t == want[0]
                    for w in want[1:]:
                        good |= t == w
                    if not good.all():
                        got, x = sorted({self.names[int(x)] for x in np.unique(t[~good])}), u[~good]
                        self.seen.setdefault(f"{name}: {a.src} needs {ok}, finds {got}: {where(self.n, x, x + 1)}", when)
                    if a.fresh and k in self.last:
                        old = (self.when[u] <= self.last[k]) & good
                        if old.any():
                            self.seen.setdefault(f"{name}: {a.src} reads {ok} that nobody has written since it ran last: {where(self.n, u[old], u[old] + 1)}", when)
                    if a.fresh:
                        self.last[k, "next"] = self.now
            for a in book.list:
                if a.kind in "WZA" and a.p[0] == p:
                    i = self.id("zero" if a.kind == "Z" else a.label if isinstance(a.label, str) else a.label[0])
                    if len(a.a) < 3000:
                        for x, y in zip(a.a.tolist(), a.b.tolist()):
                            self.tag[x:y], self.when[x:y] = i, self.now
                    else:
                        u = units(a.a, a.b)
                        self.tag[u], self.when[u] = i, self.now
        for k in [k for k in self.last if k[1] == "next" and len(k) == 2]:
            self.last[k[0]] = self.last.pop(k)


# ---- models. b: Book, k: kernel, P: all kernels of the program, i: core index; offsets count from the block's start
def gi(c):
    return c[1] * 11 + c[0]


def num(k, n):
    return int(k.d[n])


CTL_SH = 0x0  # the shuffle's words: S_ARR .. S_TABLE below 0x80, notes, stamps; packet headers 0x400-0xC00
SRC = {"shuffle out": ("out16",), "shuffle in": ("bout",), "shuffle 1": ("glue1",), "shuffle 2": ("tiles",), "shuffle y": ("glu",), "engram shuffle": ("eng16",), "lists": ("ex",), "parts": ("part",)}
DST = {"shuffle out": "parts", "shuffle in": "home", "shuffle 1": "routed", "shuffle 2": "qparts", "shuffle y": "home", "engram shuffle": "eparts", "lists": "ex", "parts": "sum"}


def loads(b, core, common, a, src, p=1):
    """p_load.hpp"""
    n, a = common[a], a + 1
    for _ in range(n):
        addr, w, to = common[a : a + 3]
        a += 3
        t = b.buf[addr]
        me = core // 11 if w >> 8 & 1 else core
        size = w >> 16 or (w & 0xFF) * 16384
        im = t.a.reshape(4, -1).view(np.uint8)
        for c in ALL4:
            v = im[c, me * size : me * size + size].reshape(-1, UNIT).any(1)
            edge = np.flatnonzero(np.diff(np.r_[-1, v.astype(int), -1]))
            for x, y in zip(edge[:-1], edge[1:]):
                b.add("W" if v[x] else "Z", "image" if v[x] else "zero", core, to + int(x) * UNIT, int(y - x) * UNIT, src, p, chips=[c])


def shuffle_rd(b, k, name, chip):
    ctl, scr, table, pages = k.common[1:5]
    x = b.buf[table].a.reshape(4, -1).view(np.uint8)[chip]
    lane = "LANE" in k.d
    pk = num(k, "S_PACKET")
    want = lambda s: SRC[name]
    if name == "lists":  # tokens behind the chunk's end and those with fewer than 512 groups have no list; nor does anyone read it
        from models.autoports.tencent_hy4_1_flash.tests import p_l1_att as A

        ok = A.with_lists(chip, k.row0)
        want = lambda s: ("ex",) if s in ok else None
    for c, rt in k.rt.items():
        i = rt[0]
        first, off, size = rt[1:4]
        t = x[first * 16384 + off :][:size].view(np.uint32)
        me = dict(chips=[chip])
        b.add("W", "table", i, scr, size, k.src, 0, **me)
        nl, nh = int(t[0]), int(t[1])
        e = t[4 : 4 + 4 * (nl + nh)].reshape(-1, 4)
        assert lane or nl == 0
        b.add("R", ("table",), i, scr, 16 + 16 * (nl + nh), k.src, 1, **me)
        for w in e[nl:]:
            s = (int(w[0] >> 8 & 0xFF) - 2) * 11 + int(w[0] & 0xFF) - 1
            assert (int(w[0] >> 24) - 2) * 11 + int(w[0] >> 16 & 0xFF) - 1 == i
            b.add("R", want(s), s, int(w[1] & 0xFFFF) * 64, int(w[2]), k.src, 1, **me)
            b.add("W", DST[name], i, int(w[1] >> 16) * 64, int(w[2]), k.src, 1, **me)
        if lane:
            b.add("A", "ring", i, scr + pages * 16384, 65536, k.src, 1, sync="ring", **me) if 0 else b.add("W", "ring", i, scr + pages * 16384, 65536, k.src, 1, sync="ring", **me)
            d = {(5, 0): 1, (6, 0): 1, (4, 0): -1, (7, 0): -1}[c]
            to = None
            for w in e[:nl]:
                s, q = (int(w[0] >> 8 & 0xFF) - 2) * 11 + int(w[0] & 0xFF) - 1, (int(w[0] >> 24) - 2) * 11 + int(w[0] >> 16 & 0xFF) - 1
                n, r = int(w[2] & 0xFFFF), int(w[2]) >> 16 & 0xFF
                assert n <= pk
                b.add("R", want(s), s, int(w[1] & 0xFFFF) * 64, n, k.src, 1, **me)
                dst = to if to is not None else int(w[1] >> 16) * 64
                b.add("W", DST[name], q, dst, n, "link", 1, chips=[(chip + d * h) % 4 for h in range(r >> 4, (r >> 4) + (r & 15))])
                to = dst + n if int(w[2]) >> 25 & 1 else None
            b.add("R", ("zero", "image", "shuffle words"), i, ctl + 0x40, 0x30, k.src, 0, sync="words", fresh=False, **me)
            b.add("W", "shuffle words", i, ctl + 0x40, 0x30, k.src, 1, sync="words", **me)
        b.add("A", ("shuffle words", "zero"), i, ctl, 0x20, k.src, 1, sync="words", fresh=False, **me)
        b.add("W", "stamps", i, ctl + 0xC0, 0x20, k.src, 1, sync="stamps", **me)
        if chip == 0:
            loads(b, i, k.common, 5, k.src)


def shuffle_tx(b, k, name, chip):
    ctl = k.common[1]
    for c in k.cores:
        i, me = gi(c), dict(chips=[chip])
        b.add("A", ("shuffle words", "zero"), i, ctl + 0x20, 0x20, k.src, 1, sync="words", fresh=False, **me)
        b.add("W", "shuffle words", i, ctl + 0x80, 0x10, k.src, 1, sync="words", **me)
        b.add("W", "headers", i, ctl + 0x400, 0x800, k.src, 1, **me)
        b.add("R", ("ring",), i, k.common[2] + k.common[4] * 16384, 65536, k.src, 1, sync="ring", **me)
        b.add("R", ("table",), i, k.common[2], 16, k.src, 1, **me)
        if "SIDE_ARGS" in k.d:
            side(b, k, i, k.rt[c][0], chip)


def side(b, k, i, w, chip):
    me, k0, root = w & 0xFF, w >> 8 & 0xFF, w >> 16
    if me == 0xFF:
        return
    if "SIDE_CONSTS" in k.d:
        consts(b, k, i, root, 1, "side", [chip])
    if "SIDE_PARK" in k.d:
        park(b, i, num(k, "PK_AT"), num(k, "PK_BYTES"), num(k, "SIDE_PARK") == 1, "side", chip if isinstance(chip, range) else [chip], num(k, "PK_FROM") * 16384, num(k, "PK_TO") * 16384)


def park(b, i, at, size, out, src, chips=ALL4, first=0, end=1 << 30):
    """at: post weights (8192), behind them the residual; the bytes first .. end of both"""
    for name, lo, hi in (("post", 0, 8192), ("residual", 8192, size)):
        lo, hi = max(lo, first), min(hi, end)
        if lo < hi and out:
            b.add("R", (name, "zero") if name == "post" else (name,), i, at + lo, hi - lo, src, (0, 1), fresh=False, chips=chips)
        elif lo < hi:
            b.add("W", name, i, at + lo, hi - lo, src, (0, 1), chips=chips)


def consts(b, k, i, root, p, src, chips=ALL4):
    n = num(k, "BN")
    for h in range(n):
        for f in range(2):
            b.add("W", "consts", i, num(k, "B_WN") + h * 4096 + f * 1024, 512, src, p, chips=chips)
        for q in range(4):
            for f in range(2):
                b.add("W", "consts", i, num(k, "B_F") + (4 * h + q) * 2048 + f * 1024, 512, src, p, chips=chips)
    if root:
        b.add("W", "consts", i, num(k, "B_K"), 512, src, p, chips=chips)


def boundary(b, P, name):
    """phases: 0 constants, 1 first sums (parts), 2 update, 3 next input; ordered by H_PAR, H_MSG .. H_RET"""
    for k in P:
        if k.src != "p_b_c.cpp":
            if k.src == "p_b_rd.cpp" and "LOADED" not in k.d:
                for c in k.cores:
                    consts(b, k, gi(c), "ROOT" in k.d, 0, k.src)
            if k.src == "p_b_dm.cpp":
                for c in k.cores:
                    b.add("A", ("counters", "zero"), gi(c), num(k, "B_CTL") + 0x100, 0x20, k.src, 0, sync="bc", fresh=False)
            continue
        D = {n: int(v) for n, v in k.d.items()}
        n, m = D["BN"], D["BM"]
        for c in k.cores:
            i = gi(c)
            a = lambda kind, label, off, size, p, **q: b.add(kind, label, i, off, size, k.src, p, **q)
            a("R", ("parts", "zero"), D["B_PART"], 4 * n * (1088 if "B_PART8" in D else 2048), 1)
            a("W", "bos", D["B_OS"], n * 4096, 1, own=True)
            a("W", "bs", D["B_S"], 5 * 4096 + (m + 3) // 4 * 4 * 2048, (0, 3), sync="messages")
            a("W", "stamps", D["B_CTL"] + 0x140, 0x10, (0, 3))
            for h in range(n):
                for f in range(2):
                    a("R", ("consts",), D["B_WN"] + h * 4096 + f * 1024, 512, (2, 3))
                for q in range(4):
                    for f in range(2):
                        a("R", ("consts",), D["B_F"] + (4 * h + q) * 2048 + f * 1024, 512, 2)
            if "ROOT" in D:
                a("R", ("consts",), D["B_K"], 512, 2)
            a("R", ("bos",), D["B_OS"], n * 4096, 2, own=True)
            a("R", ("post", "zero"), D["B_PP"] + 4096, 4096, 2, sync="post", fresh=False)  # what the boundary before left; the new ones come behind the update
            a("W", "post", D["B_PP"], 8192, 3, sync="post")
            a("A", "residual", D["B_RES"], 4 * n * 4096, (2, 3), fresh=False)
            a("W", "bv", D["B_V"], 4 * n * 2048, 2, own=True)
            a("W", "bx", D["B_X"], n * 4096, 3, own=True)
            a("W", "bout", D["B_OUT"], n * 2048, 3)


def edge(b, P, chip):
    """two exchanges with the boundary beside them, one chip. No phases: a row of tokens may be through while another one's parts still
    come, and other chips may be ahead or behind. So everything may touch everything, except what a count, a flag or a circular buffer
    orders (sync): parts, next inputs, constants, the root's messages; os and x: p_b_c.cpp's own order"""
    at, on = (0, 9), dict(chips=[chip])
    way = {(10, 8): 1, (10, 7): 1, (10, 9): -1, (10, 6): -1}  # right or left, by lane
    core = lambda xy: ((xy >> 8 & 0xFF) - 2) * 11 + (xy & 0xFF) - 1
    lanes = [gi(c) for k in P if k.src == "p_s_tx.cpp" for c in k.cores]
    for k in P:
        if k.src == "p_be_rd.cpp":
            ctl, scr, table, pages = k.common[1:5]
            x = b.buf[table].a.reshape(4, -1).view(np.uint8)[chip]
            assert [core(k.common[num(k, "LANES_AT") + j]) for j in range(4)] == [gi(c) for c in way]
            for c, rt in k.rt.items():
                i, first, off, size = rt[:4]
                t = x[first * 16384 + off :][:size].view(np.uint32)
                nl, pulls, pushes = int(t[0]), int(t[1]) & 0xFFFF, int(t[1]) >> 16
                assert ("LANE" in k.d) == (i in lanes) and (nl == 0 or i in lanes) and (pushes == 0 or rt[4])
                e = t[4 : 4 + 4 * (nl + pulls + pushes)].reshape(-1, 4).astype(np.int64)
                b.add("W", "table", i, scr, size, k.src, at, sync="table", **on)
                b.add("R", ("table",), i, scr, 16 + 16 * len(e), k.src, at, sync="table", **on)
                to = None
                for j, w in enumerate(e):
                    s, q, so, do, n = core(int(w[0])), core(int(w[0] >> 16)), int(w[1] & 0xFFFF) * 64, int(w[1] >> 16) * 64, int(w[2] & 0xFFFF)
                    late = bool(w[3]) if j < nl else j >= nl + pulls
                    assert not w[3] or w[3] == s + 1
                    b.add("R", ("bout",) if late else ("out16",), s, so, n, k.src, at, sync="bout" if late else None, **on)
                    chips = [chip]
                    if j < nl:
                        r = int(w[2] >> 16 & 0xFF)
                        chips = [(chip + way[c] * h) % 4 for h in range(r >> 4, (r >> 4) + (r & 15))]
                        do = do if to is None else to
                        to = do + n if w[2] >> 25 & 1 else None
                    else:
                        assert (s if late else q) == i
                    b.add("W", "home" if late else "parts", q, do, n, "link" if j < nl else k.src, at, sync=None if late else "parts", chips=chips)
                if nl:
                    b.add("W", "ring", i, scr + pages * 16384, 65536, k.src, at, sync="ring", **on)
                b.add("A", ("shuffle words", "zero"), i, ctl, 0x80, k.src, at, sync="words", fresh=False, **on)
                b.add("A", ("edge words", "zero"), i, ctl + 0x160, 0x50, k.src, at, sync="words", fresh=False, **on)
                b.add("W", "stamps", i, ctl + 0xC0, 0x20, k.src, at, sync="stamps", **on)
                if i in lanes:
                    b.add("A", ("edge words", "zero"), i, ctl + 0x200, 440, k.src, at, sync="words", fresh=False, **on)
                    b.add("W", "shuffle words", i, ctl + 0x80, 0x10, "p_s_tx.cpp", at, sync="words", **on)
                    b.add("W", "headers", i, ctl + 0x400, 0x800, "p_s_tx.cpp", at, **on)
                    b.add("R", ("ring",), i, scr + pages * 16384, 65536, "p_s_tx.cpp", at, sync="ring", **on)
                if chip == 0:
                    loads(b, i, k.common, 5, k.src, at)
        if k.src == "p_b_dm.cpp":
            for c, rt in k.rt.items():
                b.add("A", ("counters", "zero"), gi(c), num(k, "B_CTL") + 0x100, 0x20, k.src, at, sync="bc", fresh=False, **on)
                if "SIDE_PARK" in k.d:
                    park(b, gi(c), num(k, "PK_AT"), num(k, "PK_BYTES"), num(k, "SIDE_PARK") == 1, k.src, [chip], num(k, "PK_FROM") * 16384, num(k, "PK_TO") * 16384)
                n, i = num(k, "BN"), gi(c)
                assert (rt[0] >> 16) == ("ROOT" in k.d) and (rt[0] >> 8 & 0xFF) == rt[1] * n and rt[0] & 0xFF != 0xFF
                for h in range(n):
                    for f in range(2):
                        for kind, src in (("W", k.src), ("R", "p_b_c.cpp")):
                            lab = "consts" if kind == "W" else ("consts",)
                            b.add(kind, lab, i, num(k, "B_WN") + h * 4096 + f * 1024, 512, src, at, sync="consts", **on)
                            for q in range(4):
                                b.add(kind, lab, i, num(k, "B_F") + (4 * h + q) * 2048 + f * 1024, 512, src, at, sync="consts", **on)
                if "ROOT" in k.d:
                    b.add("W", "consts", i, num(k, "B_K"), 512, k.src, at, sync="consts", **on)
                    b.add("R", ("consts",), i, num(k, "B_K"), 512, "p_b_c.cpp", at, sync="consts", **on)
        if k.src == "p_b_c.cpp":
            D = {n: int(v) for n, v in k.d.items()}
            n, m = D["BN"], D["BM"]
            for c in k.cores:
                a = lambda kind, label, off, size, sync=None, **q: b.add(kind, label, gi(c), off, size, k.src, at, sync=sync, chips=[chip], **q)
                a("R", ("parts",), D["B_PART"], 4 * n * (1088 if "B_PART8" in k.d else 2048), "parts")
                a("W", "bs", D["B_S"], 5 * 4096 + (m + 3) // 4 * 4 * 2048, "messages")
                a("W", "stamps", D["B_CTL"] + 0x140, 0x10)
                a("W", "bos", D["B_OS"], n * 4096, "osx")
                a("R", ("bos", "bx"), D["B_OS"], n * 4096, "osx")
                a("R", ("post", "zero"), D["B_PP"] + 4096, 4096, "post", fresh=False)
                a("W", "post", D["B_PP"], 8192, "post")
                a("A", "residual", D["B_RES"], 4 * n * 4096, fresh=False)
                a("W", "bv", D["B_V"], 4 * n * 2048)
                if D["B_X"] != D["B_OS"]:
                    a("W", "bx", D["B_X"], n * 4096)
                a("W", "bout", D["B_OUT"], n * 2048, "bout")


HOME = {"attention matmul": ("home",), "o_proj": ("attention",), "matmul 1": ("home",), "matmul 2": ("sum4",), "matmul 3": ("routed",), "dense 1": ("home",), "dense 2": ("home",), "engram matmul": ("ehome",)}


def matmul(b, P, name, mm):
    """phases 0 everything; the circular buffers and counters order it"""
    w, h, c = P
    B0, im = w.common[0] - b.base, mm.image.reshape(110, -1)
    st = num(w, "M_STAGE") if "M_STAGE" in w.d else None
    kb, steps, rows_, cols = mm.kb, mm.steps, mm.per, num(c, "M_COLS")
    for i, (x, y) in enumerate(GRID):  # tokens, passed on behind the acknowledgements
        b.cast("p_m_w.cpp", 0, i, (0, y, 10, y), ("row", y))
        b.cast("p_m_h.cpp", 1, i, (x, 0, x, 9), ("column", x))
    cb0 = [x for x in P.cbs if x.i == 0][0]
    cb1 = [x for x in P.cbs if x.i == 1][0]
    for x, y in GRID:
        i, r = y * 11 + x, mm.rows[x]
        nc, n = len(mm.P[y][0]), int(im[i, 0x800:0x804].view(np.uint32)[0])
        for at, size in ((0x200, 32 * nc), (0x700, 40), (0x800, 16 + 16 * n)):
            b.add("R", ("image", "zero"), i, B0 + at, size, "p_m_*", 0)
        b.add("A", "counters m", i, B0, 0x60, "p_m_*", 0, sync="mm", fresh=True) if 0 else None
        b.add("R", ("zero",), i, B0, 0x60, "p_m_*", 0, sync="mm")
        b.add("W", "counters m", i, B0, 0x60, "p_m_*", 0, sync="mm")
        b.add("W", "stamps", i, B0 + 0x100, 0x14, "p_m_*", 0, sync="stamps")
        b.add("W", "cb0", i, cb0.off, cb0.size, "p_m_h.cpp", 0, sync="cb0")
        b.add("R", ("cb0",), i, cb0.off, 2 * r * kb * 2048 if r == rows_ else 0, "p_m_c.cpp", 0, sync="cb0", fresh=False)
        b.add("W", "cb1", i, cb1.off, cb1.size, "p_m_w.cpp", 0, sync="cb1")
        if st is not None:
            own = sum(int(v[2]) for v in im[i, 0x810 : 0x810 + 16 * n].view(np.uint32).reshape(-1, 4))
            b.add("W", "stage", i, B0 + st, own, "p_m_w.cpp", 0, sync="stage")
        blocks = len([s for s in range(steps) if s % 10 == y])
        b.add("R", HOME[name], i, B0 + num(c, "M_HOME"), blocks * r * kb * 2048, "p_m_h.cpp", 0)
        nout = len(mm.P[y][1])
        for q in range(r):
            if mm.keep:
                b.add("A", ("out32",), i, B0 + num(c, "M_OUT") + q * cols * 4096, nout * 4096, "p_m_c.cpp", 0)
            else:
                b.add("W", "engraw" if name == "engram matmul" else "raw" if name == "attention matmul" else "out32", i, B0 + num(c, "M_OUT") + q * cols * 4096, nout * 4096, "p_m_c.cpp", 0)


LAST = {}
GLUE = {"glue 1": (("out32",), "glue1"), "o_proj to bf16": (("out32",), "out16"), "glue 5": (("out32",), "out16"), "dense to bf16": (("out32",), "out16"), "sums to bf16": (("sums",), "sums16"), "add parts": (("qparts",), "sum4"), "glu": (("out32",), "glu"), "engram to bf16": (("engraw",), "eng16")}


def glue(b, P, name):
    k = P[0]
    src, dst = GLUE[name]
    small = num(k, "G_PLANES") == 16
    s16, s32 = (1024, 2048) if small else (2048, 4096)
    ins = 2048 if name == "add parts" else s32
    s16 = 1088 if "G_OUT8" in k.d else s16
    mm = LAST.get("mm") if src == ("out32",) or src == ("engraw",) else None  # columns that a core has fewer than others hold nothing
    for c, rt in k.rt.items():
        i = gi(c)
        for q in range(rt[0]):
            op, n, s, ss, d, ds, m, m2 = rt[1 + 8 * q : 9 + 8 * q]
            for t in range(n):
                if mm and op == 0 and n > mm.rows[c[0]] and t % mm.cols >= len(mm.P[c[1]][1]):
                    b.add("W", "nothing", i, d + t * ds, s16, k.src + " pack", 0)
                    continue
                b.add("R", src, i, s + t * ss, ins, k.src + " unpack", 0)
                if op == 3:
                    for v in range(1, 4):
                        b.add("R", src, i, s + t * ss + v * m, ins, k.src + " unpack", 0)
                if op == 2:
                    b.add("R", ("image", "zero"), i, m, 4096, k.src + " unpack", 0)
                    b.add("W", dst, i, d + t * ds, 4096, k.src + " pack", 0)
                    b.add("W", dst, i, d + t * ds + m2, 4096, k.src + " pack", 0)
                else:
                    b.add("W", dst, i, d + t * ds, s16, k.src + " pack", 0)


def xmap(k):
    """p_x.hpp"""
    d = {n: num(k, n) for n in ("PT", "PCAP", "PNI", "PW", "PSLOTS", "PXH", "PACC", "PINB", "PRING")}
    return Any(**d)


def glue2(b, P, name, M):
    rows = [k for k in P if k.src == "p_g_rows.cpp"][0]
    X, m, R = rows.common[0] - b.base, xmap(rows), len(rows.cores)
    cb = {x.i: x for x in P.cbs}
    if "G_PULL" in rows.d:
        for r in range(R):
            b.add("W", "sum rows", r, cb[0].off, 96 * 1024, "p_g_rows.cpp", 0, sync="cb0")
            b.add("R", ("sum rows",), r, cb[0].off, 96 * 1024, "p_g_tilize.cpp", 0, sync="cb0")
            b.add("W", "tiles", r, cb[1].off, 96 * 1024, "p_g_tilize.cpp", 0)
            for t in range(32 * r, 32 * r + 32):
                b.add("R", ("sums16",), gi(M.readers[t % 32]), X + rows.common[1] + t // 32 * 3072, 3072, "p_g_rows.cpp", 0)
        return
    for r in range(R):
        b.add("R", ("routed",), r, cb[0].off, 96 * 1024, "untilize", 0)
        b.add("W", "rows", r, cb[1].off, 96 * 1024, "untilize", 0, sync="cb1")
        b.add("R", ("rows",), r, cb[1].off, 96 * 1024, "p_g_rows.cpp", 0, sync="cb1")
        for t in range(32 * r, 32 * r + 32):
            b.add("W", "xrows", t % 110, X + m.PXH + t // 110 * 3072, 3072, "p_g_rows.cpp", 0)
    N, wk = m.PT // 32, [gi(c) for c in M.workers]
    for k in P:
        if k.src in ("p_g_topk.cpp", "p_g_top.cpp"):
            new = k.src == "p_g_top.cpp"
            key, score = k.common[2:4] if new else k.common[1:3]
            for c, rt in k.rt.items():
                i = gi(c)
                mine = range(i, m.PT, 110) if new else range(rt[0] * N, rt[0] * N + N)
                for j, t in enumerate(mine):
                    at = (t % 32 >> 4) * 2048 + (t % 32 & 15) * 64
                    for e in range(16):
                        for f in range(2):
                            for o in (key, score):
                                b.add("R", ("routed",), t // 32, X + o + e * 4096 + at + f * 1024, 64, k.src, 0)
                    b.add("W", "ids", wk[t // N], X + 0xC000 + t % N * 32, 32, k.src, 0)
                    b.add("W", "wts", wk[t // N], X + 0xE000 + t % N * 64, 64, k.src, 0)
                    if new:
                        b.add("W", "top", i, X + num(k, "G_TOP") + j * 4096, 4096, k.src, 0, sync="top")
                if new:
                    b.add("R", ("zero",), i, X + 0x6000, 0x50, k.src, 0, sync="top")
                    b.add("W", "scratch", i, X + 0x6000, 0x50, k.src, 0, sync="top")
                    if rt[1]:
                        b.add("Z", "zero", i, X + k.common[1], 512, k.src, 1 if "G_SHARED" in k.d else 0)
                elif mine:
                    b.add("W", "scratch", i, X + 0x6000, 4096, k.src, 0, own=True)
        if k.src == "p_g_zero.cpp":
            zero(b, k)


def zero(b, k):
    for c in k.cores:
        b.add("Z", "zero", gi(c), k.common[0] - b.base, k.common[1] * 4, k.src, 0)


def experts(b, P, name, M):
    """phases: 0 the workers' index phase, 1 the list, 2 tasks, 3 the readers' last check"""
    work = [k for k in P if k.src == "p_x_work.cpp"][0]
    X, m = work.common[0] - b.base, xmap(work)
    wk, rd, T = [gi(c) for c in M.workers], [gi(c) for c in M.readers], m.PT
    N, PER, q = T // 32, 16, M.xcb
    a = lambda kind, label, i, off, size, src, p, **v: b.add(kind, label, i, X + off, size, src, p, **v)
    w, o, s, ad, cp = "p_x_work.cpp", "p_x_out.cpp", "p_x_serve/read/send", "p_x_add.cpp", "p_x_c2.cpp"
    a("W", "one", wk[0], 0x60, 16, w, 0) if 0 else a("R", ("image",), wk[0], 0x60, 16, w, 1)
    for i in range(110):
        a("R", ("image", "zero"), i, 0x7400, 4 * 220, "all", (0, 3))
        for z, v in ((0x00, "rows"), (0x10, "sched"), (0x20, "list"), (0x30, "ticket"), (0x50, "freed"), (0x70, "head")):
            a("R", ("zero",), i, z, 16, "counters", 0, sync=v)
            a("W", "counters x", i, z, 16, "counters", (0, 3), sync=v)
        a("W", "tasks", i, 0x200, 16 + 4 * min(16 * T // 16 + 512, 1788), w, 1) if 0 else a("W", "tasks", i, 0x200, 16 + 4 * (512 + 16 * T // m.PCAP), w, 1)
        a("R", ("tasks",), i, 0x200, 16 + 4 * (512 + 16 * T // m.PCAP), "all", (2, 3))
    for j in range(32):
        i = wk[j]
        a("R", ("ids",), i, 0xC000, N * 32, w, 0)
        a("R", ("wts",), i, 0xE000, N * 64, w, 0)
        a("W", "ownout", i, 0x3800, 512 * 4, w, 0, own=True)
        a("W", "entries", i, 0x8000, N * 16 * 8, w, 0)
        a("R", ("entries",), i, 0x8000, N * 16 * 8, w, 2)
        for n in range(32):
            a("W", "ownin", i, 0x1E00 + n * PER * 4, PER * 4, w, 0, sync="rows")
        a("R", ("ownin",), i, 0x1E00, 32 * PER * 4, w, 0, sync="rows")
        a("W", "ownrow", i, 0x2600, PER * 32 * 4, w, 0)
        a("R", ("ownrow",), i, 0x2600, PER * 32 * 4, w, 2)
        a("W", "totout", i, 0x3400, PER * 2, w, 0)
        a("W", "totin", wk[0], 0x3000 + j * PER * 2, PER * 2, w, 0, sync="sched")
    a("R", ("totin",), wk[0], 0x3000, 32 * PER * 2, w, 1, sync="sched")
    rows = {}
    for t in range(T):
        a("R", ("xrows",), t % 110, m.PXH + t // 110 * 3072, 3072, w, 2)
    for i in wk:
        a("W", "ret", i, 0x40, 16, w, 2, own=True)
        a("W", "stage", i, 0x3480, 128, w, 2, own=True)
        a("W", "hdr", i, 0x4000, 8192, w, 2, sync="seq") if 0 else None
        a("R", ("zero",), i, 0x4000, 16, w, 2, sync="seq") if 0 else None
        for h in range(8):
            a("R", ("zero", "image"), i, 0x4000 + h * 1024, 16, cp, 1, sync="seq")
            a("W", "hdr", i, 0x4000 + h * 1024, 1024, w, 2, sync="seq")
        a("W", "scratch x", i, 0x6000, 128 + m.PCAP * 8 + 32 * 32, w, 2, own=True)
        a("W", "brets", i, 0x7000, 32 * 16, o, 2, own=True)
        a("W", "trailer out", i, 0x7200, 32 * 16, o, 2, own=True)
        a("W", "hland", i, 0x77F0, 4, o, 2, own=True)
        for sl in range(m.PSLOTS):
            a("R", ("zero",), i, 0x80 + sl * 16, 16, cp, 1, sync="slot")
            a("W", "flag", i, 0x80 + sl * 16, 16, s, 2, sync="slot")
            a("W", "slice", i, m.PRING + sl * 124416, 124416, s, 2, sync="slot")
        a("W", "stamps", i, 0x100, 64 * 4, "stamps", (0, 3), sync="stamps")
    for cb in P.cbs:
        if cb.off is not None and cb.size > 4096 or cb.off and cb.off >= X + m.PACC:
            for c in cb.cores:
                b.add("W", f"cb {cb.i}", gi(c), cb.off, cb.size, f"cb {cb.i}", 2, sync=f"cb {cb.i}")
    for k, i in enumerate(rd):
        a("W", "stamps", i, 0x100, 64 * 4, "stamps", (0, 3), sync="stamps")
        a("R", ("zero",), i, 0x2E00, m.PW * 16, s, 1, sync="mail")
        a("W", "mail", i, 0x2E00, m.PW * 16, w, 2, sync="mail")
        a("W", "requests", i, 0x4000, 16 * 16, s, 2, sync="ring")
        a("W", "flag out", i, 0x3480, 16 * 16, s, 2, own=True)
        a("W", "inbox", i, m.PINB, 32 * 3072, o, 2, sync="ticket")
        a("R", ("zero",), i, m.PINB + 32 * 3072, 512, ad, 0, sync="ticket")
        a("W", "trailers", i, m.PINB + 32 * 3072, 512, o, 2, sync="ticket")
        a("W", "sums", i, m.PACC, T // 32 * 6144, ad, 2)
    for z, v in ((0x10, "task"), (0x00, "sum"), (0x40, "sq"), (0x50, "ends")):
        a("R", ("zero",), rd[0], z, 16, "tickets", 0, sync={0x10: "sched", 0x00: "rows", 0x40: "sq", 0x50: "freed"}[z])
    a("W", "counters x", rd[0], 0x40, 16, "tickets", (2, 3), sync="sq")


def start(b, P, name):
    k = P[0]
    D = {n: int(v) for n, v in k.d.items()}
    n, cb = D["BN"], {x.i: x for x in P.cbs}
    for c in k.cores:
        i = gi(c)
        b.add("W", "embedding rows", i, cb[0].off, n * 2048, k.src, 0, sync="cb0")
        b.add("R", ("embedding rows",), i, cb[0].off, n * 2048, "p_t_c.cpp", 0, sync="cb0")
        b.add("Z", "zero", i, D["B_PART"], 4 * n * 2048, k.src, 0)
        b.add("Z", "zero", i, D["B_PP"], 8192, k.src, 0)
        b.add("W", "residual", i, D["B_RES"], 4 * n * 4096, "p_t_*", 0, sync="cb1")


def engram_load(b, P, name):
    k = P[0]
    for c, (core, r0, rows, step) in k.rt.items():
        for q in range(rows):
            b.add("W", "ehome", core, num(k, "E_HOME") + q * num(k, "E_KB") * 2048, num(k, "E_KB") * 2048, k.src, 1)
        loads(b, core, k.common, 2, k.src)


def engram_gates(b, P, name):
    """phases: 0 constants, 1 keys and sums, 2 messages, 3 update. Clearing the next boundary's parts is only behind the constants"""
    for k in P:
        D = {n: int(v) for n, v in k.d.items()}
        n, m, m0, m1 = D["BN"], D["BM"], D["E_M0"], D["E_M1"]
        for c in k.cores:
            i = gi(c)
            a = lambda kind, label, off, size, p, **q: b.add(kind, label, i, off, size, k.src, p, **q)
            if k.src == "p_e_rd.cpp":
                a("W", "ec", D["E_C"], 3 * n * 4096, 0)
                if "ROOT" in D and m1 == 5:
                    a("W", "emask", D["E_MASK"], 4096, 0)
                if m1 == 5:
                    a("Z", "zero", D["E_ZERO"], 4 * n * 2048, (0, 3))
                    a("Z", "zero", D["B_PP"], 8192, (0, 3))
            if k.src == "p_e_dm.cpp":
                a("A", ("counters", "zero"), D["B_CTL"] + 0x100, 0x20, 2, sync="bc", fresh=False)
                if "ROOT" in D:
                    b.add("W", "eslots", i, D["E_SLOTS"], m * 2048, k.src, 2, sync="messages")
                    a("W", "eres", D["E_RES"], 8192, 2, sync="messages")
                a("W", "eret", D["E_RET"], 8192, 2, sync="messages")
            if k.src == "p_e_c.cpp":
                a("R", ("eparts",), D["E_PART"], 4 * (m1 - m0) * n * 2048, 1)
                a("R", ("ec",), D["E_C"], 3 * n * 4096, (1, 3))
                a("R", ("residual",), D["B_RES"], 4 * n * 4096, 1, fresh=False)
                for q in range(m0, m1):
                    for t in [q] + ([5 + q, 9 + q] if q < 4 else []):
                        a("W", "esum", D["E_SUM"] + t * 4096, 4096, 1, own=True)
                if m1 == 5:
                    a("W", "eval", D["E_VAL"], n * 4096, 1, own=True)
                    a("R", ("esum",), D["E_SUM"], 13 * 4096, 2)
                    a("W", "emsg", D["E_MSG"], 4096, 2, own=True)
                    if "ROOT" in D:
                        a("R", ("emask",), D["E_MASK"], 4096, 2)
                    a("R", ("eret",), D["E_RET"], 8192, 3, sync="messages")
                    a("R", ("eval",), D["E_VAL"], n * 4096, 3, own=True)
                    a("A", "residual", D["B_RES"], 4 * n * 4096, 3, fresh=False)


def model(name, p, size, base, buf, M):
    """the Book of a program; p: Program, or one per chip"""
    b = Book(size, base, buf)
    ps = p if isinstance(p, list) else None
    b.srcs = {k.src for q in ps or [p] for k in q.kernels}
    P = KL(p.kernels, p.cbs) if ps is None else KL(ps[0].kernels, ps[0].cbs)
    srcs = {k.src for k in P}
    if not srcs & {"p_s_rd.cpp", "p_be_rd.cpp"}:  # a glue program with side work
        for k in P:
            if "SIDE_ARGS" in k.d:
                for x, rt in k.rt.items():
                    side(b, k, gi(x), rt[k.src == "p_g_rows.cpp"], ALL4)
        P = KL([k for k in P if k.src != "p_s_side.cpp"], P.cbs)
    if "p_be_rd.cpp" in srcs:
        for c, q in enumerate(ps):
            edge(b, q.kernels, c)
    elif "p_s_rd.cpp" in srcs:
        for c, q in enumerate(ps):
            for k in q.kernels:
                k.row0 = LAST.get("row0", 0)
                if k.src == "p_s_rd.cpp":
                    shuffle_rd(b, k, name, c)
                elif k.src == "p_s_tx.cpp":
                    shuffle_tx(b, k, name, c)
                else:
                    for x, rt in k.rt.items():
                        side(b, k, gi(x), rt[0], c)
    elif "p_m_w.cpp" in srcs:
        LAST["mm"] = p.mm
        matmul(b, P, name, p.mm)
    elif "p_b_c.cpp" in srcs:
        boundary(b, P, name)
    elif "p_g_c.cpp" in srcs:
        glue(b, P, name)
    elif "p_g_rows.cpp" in srcs:
        glue2(b, P, name, M)
    elif srcs == {"p_g_zero.cpp"}:
        zero(b, P[0])
    elif srcs == {"p_park.cpp"}:
        for c in P[0].cores:
            park(b, gi(c), num(P[0], "PK_AT"), num(P[0], "PK_BYTES"), "PARK" in P[0].d, "p_park.cpp")
    elif "p_x_work.cpp" in srcs:
        experts(b, P, name, M)
        b.cast("p_x_work.cpp", 0, 0, (0, 0, 10, 9), "tasks")  # the only sender, acknowledged; the whole grid is more than it uses
    elif "p_t_dm.cpp" in srcs:
        start(b, P, name)
    elif "p_e_load.cpp" in srcs:
        engram_load(b, P, name)
    elif "p_e_c.cpp" in srcs:
        engram_gates(b, P, name)
    else:
        from models.autoports.tencent_hy4_1_flash.tests import p_l1_att

        p_l1_att.model(b, P, name, ps, LAST)
        LAST.update(p_l1_att.ROW)
    return b.done()


class KL(list):
    def __init__(self, k, cbs):
        super().__init__(k)
        self.cbs = cbs


# ---- the chain, built as prefill.py builds it, with stand-in weights
LAYERS = [0, 1, 2, 3, 5, 6, 11, 12, 13, 41]  # every kind of transition between two layers


def build(D, T, size, layers):
    from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
    from models.autoports.tencent_hy4_1_flash.tt.prefill import chain as C, dsa, dsa2, dsa3, frame as F, swa

    F.dram = C.dram = D.dram
    if not hasattr(F.Frame, "plain"):
        F.Frame.plain = F.Frame.matmul

        def matmul(self, mm, *a, **k):
            p = self.plain(mm, *a, **k)
            p.mm = mm
            return p

        F.Frame.matmul = matmul
    few = lambda *a, **k: np.zeros((4, 1, F.PAGE), np.uint8)
    F.constants = lambda hc, m: Buf(few())
    F.shared_down = F.dense_down = F.engram_constants = few
    C.Hc = MagicMock()
    F.bias_image = lambda *a: np.full((4, 10, F.PAGE), 1, np.uint8)
    W = Any(off={l: I.offsets(l) for l in range(42)}, buf=collections.defaultdict(Buf), embedding=Buf)
    l1 = Buf()
    page = Buf()
    s, d = [l for l in layers if l not in F.L.DSA], [l for l in layers if l in F.L.DSA]
    pool = Any(pool=[Buf(), Buf(), Buf(), Buf()], pool_stride=[0, 0], dsa=list(F.L.DSA))
    fake = lambda *names: Any(**{n: collections.defaultdict(Buf) for n in names})
    att = {}
    if s:
        att["swa"] = swa.Swa(None, None, T, l1, F.IMG, s, (Buf(), 1, s), page, fixed=fake("w", "const"))
    if d:
        att["dsa"] = dsa.Dsa(None, None, T, l1, F.IMG, d, pool, page, fixed=fake("const", "wq", "wa", "sink"))
    fixed = C.Fixed(None, Any(raw=lambda n: MagicMock()), W, layers, stop=41)
    c = C.Chain(None, fixed, W, T, l1, size, att, page)
    return c, l1.addr


def main():
    size = 0x15A000
    args = [a for a in sys.argv[1:] if a.isdigit()]
    sizes = [int(a) for a in args] or [128, 512, 2048]
    layers = list(range(42)) if "all" in sys.argv else LAYERS
    D = install()
    from models.autoports.tencent_hy4_1_flash.tests import p_l1_att as att
    import time

    t0, books, chains = time.time(), {}, {}
    bad = 0
    for T in sizes:
        c, base = build(D, T, size, layers)
        chains[T] = c.progs
        cases = [("start 8192", dict(start=8192, end=None, T=T)), ("start 0", dict(start=0, end=None, T=T)), ("start 256, 40 tokens", dict(start=256, end=40, T=T)), ("the last chunk of a million", dict(start=(1 << 20) - 2048, end=None, T=T))]
        found, names = collections.OrderedDict(), collections.Counter()
        for n, case in cases:
            att.CASE.update(case)
            for l, name, p, _ in c.progs:
                fixed_ = name != "lists" and not any(k.src.startswith(("p_k_", "p_d1", "p_d2", "p_d3")) for k in (p[0] if isinstance(p, list) else p).kernels)
                key = (T, None if fixed_ else n, id(p))
                if key not in books:
                    books[key] = model(name, p, size, base, BUFS, c.mlp)
                    names[name] += 1
                    for t in conflicts(name, books[key]) + crossings(name, books[key]):
                        found.setdefault(t, f"layer {l}, {n}")
                books[T, n, l, name, id(p)] = books[key]
        print(f"RES T {T}: {len(c.progs)} programs, {sum(names.values())} different: {dict(names)}; {time.time() - t0:.0f} s")
        print(f"RES T {T} checks a, e: {len(found)} findings")
        for t, w in found.items():
            print("RES   ", w, "|", t)
        bad += len(found)
        sys.stdout.flush()
    S = State(size)
    order = [None, sizes[0], *([sizes[1], sizes[0]] if len(sizes) > 1 else [sizes[0]]), None, *sizes[::-1], *([sizes[0], sizes[2], sizes[1]] if len(sizes) > 2 else [])]
    zero = Book(size, 0, BUFS)
    for i in range(110):
        zero.add("Z", "zero", i, 0, 16384, "arena load")
    zero.done()
    turn = 0
    for T in order:
        if T is None:
            S.junk()
            S.run("arena load", zero, "arena load")
            before = "decode"
            continue
        n = cases[turn % 4][0]
        turn += 1
        for l, name, p, _ in chains[T]:
            S.run(name, books[T, n, l, name, id(p)], f"T {T} ({n}) behind {before}, layer {l}")
        print(f"RES {T} ({n}) behind {before}: {len(S.seen)} findings so far; {time.time() - t0:.0f} s", flush=True)
        before = T
    print(f"RES check b: {len(S.seen)} findings")
    for t, w in S.seen.items():
        print("RES   ", w, "|", t)
    print("RES", "PASS" if not bad and not S.seen else "FAIL")


if __name__ == "__main__":
    main()
