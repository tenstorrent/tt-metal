"""Prefill of a chunk of T tokens as a chain of small fused programs in one L1 block. This file: the MLP half of a layer.

  matmul 1   h -> router logits | routed input | shared experts' gate, up          (home layout -> [rows, columns] per core, fp32)
  glue 1     sigmoid + bias; routed input to bf16; silu(gate) up
  shuffle 1  routed input, scores -> all chips, core of the tile row; shared y -> home of matmul 3
  glue 2     untilize, rows to their tokens' home; top 16 and weights on the 32 index cores
  experts    partial sums per chip, a row per token on the 32 bank-side cores
  glue 3     sums to bf16; 32 rows to the core of their tile row, tilize
  shuffle 2  each quarter of the inputs of `post` to the chip that has them; glue 4 adds the four parts
  matmul 2   sums -> output (post); matmul 3: shared y -> added to it (shared_down)
  glue 5     output to bf16"""
import os

import numpy as np, torch, ttnn

from ...tools.probes.common import crs, noc
from ..cores import w_cores
from ..weights.image import Source
from ..weights.wpack import pack
from . import shuffle as S
from ..weights import layout as L
from .constants import boundary_constants, planes
from .constants import tiles as tiles32
from .device import FULL, GRID, Stage, bcbs, boundary_program, compute, dm, dram, edge_program, kernel, shuffle_program
from .place import send_nocs
from .plan import Chunk, plan

F32, B16, B8, B4 = ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b
OUT, OUTB = (B16, S.T16) if os.environ.get("P_OUT16") else (B8, S.T8)  # what a half of a layer adds, on its way to the tokens' owners; P_OUT16: to compare
CTL, IMG = 0x0, 0x1000
MIMG, XH, XIMG = 0x4000, 0x12000, 0x8000  # bytes of a matmul's tables; the experts' row inputs; the experts' tables and counters
EXPERT, NI, NR, NHOME = 124416, 32, 32, 110
PAGE = 16384


def down_pages(w, ins):
    """a matrix [3072, inputs] (bf16 bits) as whole tiles, uint8 [4 chips, input tiles / 3, 24 output groups of 4, PAGE]: 3 x 4 bfp8 tiles
    per page. ins [4, 32 n]: the inputs of each chip, -1 = none"""
    n = ins.shape[1] // 32
    out = np.zeros((4, n // 3, 24, PAGE), np.uint8)
    for c in range(4):
        t = pack(w, np.arange(3072), ins[c], "bfp8", 32)  # [n, 96, 1088]
        out[c, :, :, : 12 * 1088] = t.reshape(n // 3, 3, 24, 4, 1088).transpose(0, 2, 1, 3, 4).reshape(n // 3, 24, -1)
    return out


def shared_down(layer):
    return down_pages(np.array(Source()(f"model.layers.{layer}.mlp.shared_experts.down_proj.weight")), np.arange(1536).reshape(4, 384))


def dense_down():
    """layer 0: 7 half tiles of 16 per W core (108 intermediates and 4 empty), 112 tiles, padded to 114"""
    j = np.stack([np.concatenate([np.r_[3456 * c + 108 * k + np.arange(108), np.full(4, -1)] for k in range(32)] + [np.full(64, -1)]) for c in range(4)])
    return down_pages(np.array(Source()("model.layers.0.mlp.down_proj.weight")), j)


def down_plan(P, kb, kin=12):
    """weights from down_pages; the same output places as P, a plan with all 3072 outputs"""
    out = []
    for _, cols, _ in P:
        chunks, ofs, j = [], 0, 0
        while j < len(cols):
            hf = cols[j][1] // 32
            n = 1
            while j + n < len(cols) and cols[j + n][1] // 32 == hf + n and (hf + n) // 4 == hf // 4:
                n += 1
            for q in range(kb // 3):
                addr = [((s * kb // 3 + q) * 24 + hf // 4) for s in range(kin // kb)]
                chunks.append(Chunk("down", "bfp8", n, 3, 3 * q, 0, j, ofs, q == 0, 4, hf % 4, [(p & 7, (p >> 3) * PAGE) for p in addr]))
                ofs += chunks[-1].bytes
            j += n
        out.append((chunks, cols, ofs))
    return out, kin // kb


def bias_image(P1, layer, w):
    """[4, 10, PAGE]: per grid row of the plan P1 (Mlp.NAMES) the biases of its router columns, one fp32 tile each"""
    b = w(f"model.layers.{layer}.mlp.gate.e_score_correction_bias").reshape(-1)
    im = np.zeros((4, 10, PAGE), np.uint8)
    for y in range(10):
        for r, hf in enumerate(hf for s, hf in P1[y][1] if s == "router"):
            for c in range(4):
                v = b[128 * c + hf : 128 * c + hf + 32]
                im[c, y, r * 4096 : r * 4096 + 4096] = tiles32(np.repeat(v[None], 32, 0).astype(np.float32)).reshape(-1).view(np.uint8)
    return im


class Matmul:
    """tables and shape of one 2D matmul; offsets are relative to its base (an L1 offset)"""

    def __init__(self, R, P, steps, kb, base, home, out, cbs, xy, keep=False):
        self.R, self.P, self.steps, self.kb, self.base, self.home, self.out, self.cbs, self.keep = R, P, steps, kb, base, home, out, cbs, keep
        self.per = S.per(R)
        self.rows = [max(0, min(self.per, R - x * self.per)) for x in range(S.COLS)]
        self.nc, self.cols, self.in1 = max(len(c) for c, _, _ in P), max(len(c) for _, c, _ in P), max(b for _, _, b in P)
        self.stage, self.share, self.most = None, 0, 0  # L1 offset where a core gathers its weights of all steps (None: step by step); bytes, reads
        im, load = np.zeros((110, MIMG), np.uint8), np.zeros((64, 8), np.int64)  # load: bytes that the cores ask of a bank with their q-th read
        for i, (x, y) in enumerate(GRID):
            ch = P[y][0]

            def put(at, a):
                a = np.array(a, np.uint32)
                assert at + a.nbytes <= MIMG
                im[i, at : at + a.nbytes] = a.reshape(-1).view(np.uint8)

            put(0x200, [[c.ofs, c.ct, c.kn, c.kofs, c.col, c.fmt == "bf16", c.first and not keep, c.cofs | c.stride << 8] for c in ch])
            reads = [(s, b | a // 64 << 3, c.bytes, c.ofs) for s in range(steps) for j, c in enumerate(ch) for b, a in [c.addr[s]] if (j + s * len(ch)) % S.COLS == x]
            n = len(reads)
            ask = lambda b: [((q, reads[(b + q) % n][1] & 7), reads[(b + q) % n][2]) for q in range(n)]
            begin = min(range(n), key=lambda b: sum((2 * load[at] + v) * v for at, v in ask(b)), default=0)
            for at, v in ask(begin):
                load[at] += v
            put(0x800, [(n, begin, 0, 0)] + reads)
            self.share, self.most = max(self.share, sum(r[2] for r in reads)), max(self.most, len(reads))
            put(0x700, [xy[x, j][1] for j in range(S.ROWS)])
        self.image = im

    @staticmethod
    def sizes(R, P, steps, kb):
        """bytes of inputs, outputs, buffers"""
        p = S.per(R)
        return -(-steps // S.ROWS) * p * kb * 2048, p * max(len(c) for _, c, _ in P) * 4096, 2 * (p * kb * 2048 + max(b for _, _, b in P))


class Tables:
    """A matmul's tables in DRAM, one version per set of weight addresses. The same matrices lie at different places in the images of
    layer 0, of the engram layers and of the others; everything else about the matmul must be the same, so the programs are shared."""

    def __init__(self, f, m, layer0, offs, plan_of):
        """m: Matmul for layer0; plan_of(layer, offs) -> (plan, steps)"""
        self.f, self.m, self.plan_of, self.first, self.sets = f, m, plan_of, self.key(layer0, offs), {}
        self.sets[self.first] = f.image(m.image)

    @staticmethod
    def key(layer, offs):
        return layer == 0, layer in L.DSA, layer in L.ENGRAM, repr(offs["streams"])

    @staticmethod
    def shape(P):
        return [([(c.seg, c.fmt, c.ct, c.kn, c.kofs, c.group, c.col, c.ofs, c.first, c.stride, c.cofs) for c in ch], list(cols), size) for ch, cols, size in P]

    def __call__(self, layer=None, offs=None):
        """-> (DRAM tensor, size word) for this layer; without arguments for layer0"""
        k = self.first if layer is None else self.key(layer, offs)
        if k not in self.sets:
            P, steps = self.plan_of(layer, offs)
            m = self.m
            assert steps == m.steps and self.shape(P) == self.shape(m.P), f"layer {layer}: another matmul, not only other addresses"
            self.sets[k] = self.f.image(Matmul(m.R, P, steps, m.kb, m.base, m.home, m.out, m.cbs, self.f.xy, m.keep).image)
        return self.sets[k]


def image_bytes(w):
    """L1 bytes of an image, from the word that describes it to p_load.hpp"""
    return w >> 16 or (w & 0xFF) * PAGE


class Frame:
    def __init__(self, m, T, size=0x15A000, cap=None, slots=3, l1=None, parked=False):
        """parked: the residual is in DRAM while this frame's stages run (only where they need its place: 2048 tokens)"""
        cap = cap or (96 if T > 512 else 64)
        self.m, self.T, self.R, self.cap, self.slots = m, T, T // 32, cap, slots
        self.st = Stage(m, size, l1)
        self.xy = {c: noc(m, c) for c in GRID}
        self.xyl = [self.xy[c] for c in GRID]
        self.regions = []
        R, p = self.R, S.per(self.R)
        g, n = S.groups(R)
        # from the top: residual, post weights, shared experts' y; then the shuffles' scratch and the first glue's outputs
        self.res = size - 4 * n * 4096
        self.pp = self.res - 8192
        self.parked = parked and T > 1024
        self.yh = (size if self.parked else self.pp) - p * 6 * 2048
        self.top = self.yh
        if not self.parked:
            self.region("residual", self.res, 4 * n * 4096, 0, 99)
            self.region("post weights", self.pp, 8192, 0, 99)

    def region(self, name, at, size, first, last):
        """L1 use between two steps of the chain; overlaps in place and time are errors"""
        assert at >= 0 and at + size <= self.st.size, (name, hex(at), hex(size))
        for n, a, s, f, l in self.regions:
            assert at + size <= a or a + s <= at or last < f or l < first, (name, hex(at), hex(at + size), first, last, "overlaps", n, hex(a), hex(a + s), f, l)
        self.regions.append((name, at, size, first, last))
        return at + size

    def fit(self, name, size, first, last, end=None):
        """the lowest free place"""
        busy = sorted((a, a + s) for _, a, s, f, l in self.regions if not (last < f or l < first))
        at = IMG
        for a, b in busy:
            if at + size <= a:
                break
            at = max(at, -(-b // 4096) * 4096)
        assert at + size <= (end or self.top), (name, hex(at), hex(size))
        self.region(name, at, size, first, last)
        return at

    def cb(self, i, off, total, fmt, page=None, tile=(32, 32), cores=FULL):
        """circular buffer inside the block; off None: only its format is used"""
        ps = page or ttnn.Tile(tile).get_tile_size(fmt)
        d = ttnn.cb_descriptor_from_sharded_tensor(i, self.st.l1, address_offset=off or 0, total_size=total or ps, core_ranges=cores)
        f = dict(buffer_index=i, data_format=fmt, page_size=ps)
        d.format_descriptors = [ttnn.CBFormatDescriptor(**f, tile=ttnn.TileDescriptor(ttnn.Tile(tile)))]
        return d

    def B(self):
        return self.st.l1.buffer_address()

    def image(self, im, least=64):
        """[110, bytes] or [4, 110, bytes] -> (DRAM tensor, pages or bytes per core as p_load.hpp wants them); only zeros are cut
        off, and not from the first `least` bytes: counters there have to be cleared"""
        im = im if im.ndim == 3 else np.repeat(im[None], 4, 0)
        used = max([least, *(np.flatnonzero(im.any((0, 1)))[-1:] + 1)])
        slot = 1 << int(used - 1).bit_length()
        if slot >= PAGE:
            return dram(self.m, im, PAGE), im.shape[2] // PAGE
        x = np.zeros((4, -(-110 * slot // PAGE), PAGE), np.uint8)
        x.reshape(4, -1)[:, : 110 * slot] = im[:, :, :slot].reshape(4, -1)
        return dram(self.m, x, PAGE), slot << 16

    def gather(self, name, mm, t):
        """room for a matmul's weights at step t (p_m_w.cpp, M_STAGE); behind all other regions of that step.
        Not at 2048 tokens: slower there than step by step (o_proj 333 us instead of 306, matmul 1 106 instead of 93; at 128: 116 instead of 170, 42 of 45)"""
        assert mm.most <= 15, mm.most  # one transaction id each
        mm.stage = self.fit(name, mm.share, t, t)

    # ---- programs
    def matmul(self, mm, weights, fid="HiFi3"):
        d = dict(M_STEPS=mm.steps, M_KB=mm.kb, M_NC=mm.nc, M_ROWS=mm.per, M_COLS=mm.cols, M_HOME=mm.home - mm.base, M_OUT=mm.out - mm.base)
        d = [*d.items(), *([("M_STAGE", mm.stage - mm.base)] if mm.stage else [])]
        a, common = mm.per * mm.kb * 2048, [self.B() + mm.base, weights.buffer_address()]
        cbs = [self.cb(0, mm.cbs, 2 * a, B16, a), self.cb(1, mm.cbs + 2 * a, 2 * mm.in1, ttnn.uint32, mm.in1), self.cb(2, None, 0, B8), self.cb(3, None, 0, B16), self.cb(4, None, 0, B16), self.cb(5, None, 0, F32)]
        xy, P, rows = self.xy, mm.P, mm.rows
        ks = [kernel("p_m_w.cpp", FULL, dm(1, 0), {(x, y): [len(P[y][0]), xy[0, y][1], x, *(xy[q, y][0] for q in range(11))] for x, y in GRID}, common, d),
              kernel("p_m_h.cpp", FULL, dm(0, 1), {(x, y): [y, rows[x], xy[x, 0][0], xy[x, 9][1], xy[x, 0][1]] for x, y in GRID}, common, d),
              kernel("p_m_c.cpp", FULL, compute(fid), {(x, y): [len(P[y][0]), rows[x]] for x, y in GRID}, common, d)]  # fmt: skip
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    def glue(self, runs, fmt=F32, tile=(32, 32), out=B16):
        """out: format of the results, bfp8 only for copies (operation 0). runs: core index -> [(operation, n, source, stride, destination, stride, more, more)]"""
        cores = {GRID[i]: [len(r)] + [v for w in r for v in w] for i, r in runs.items() if r}
        n = max(len(v) for v in cores.values())
        cores = {c: v + [0] * (n - len(v)) for c, v in cores.items()}
        at = crs(list(cores))
        cbs = [self.cb(0, None, 0, fmt, tile=tile, cores=at), self.cb(1, None, 0, out, tile=tile, cores=at), self.cb(2, None, 0, F32, tile=tile, cores=at)]
        assert out == B16 or all(w[0] == 0 for r in runs.values() for w in r)
        ks = [kernel("p_g_c.cpp", at, compute("HiFi4", dst32=(0,) if fmt == F32 else ()), cores, [self.B()], [("G_PLANES", tile[0]), ("G_ARGS", n), *[("G_OUT8", 1)] * (out == B8)])]
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    def table(self, runs, most=S.PKT):
        """-> (DRAM tensor, pages in L1, places in DRAM)"""
        t = S.tables(runs, self.xyl, most=most)
        x, where = S.packed(t)
        return dram(self.m, x, PAGE), t.shape[2] * 4 // PAGE, where

    def shuffle(self, runs, scratch, images=()):
        tab, pages, where = self.table(runs)
        return shuffle_program(self.st, tab, pages, CTL, scratch, images, where), tab, pages * PAGE + 16 * 4096


class Park:
    """the residual's place in DRAM while an MLP needs its place in L1; idle data movement cores move it: in the MLP with experts those of
    its glue programs, around the dense MLP those of the shuffles, whose lanes it slows down"""

    def __init__(self, f):
        g, n = S.groups(f.R)
        at, self.bytes = f.pp, f.res + 4 * n * 4096 - f.pp
        self.f, self.pages = f, -(-self.bytes // PAGE)
        assert not f.parked and at % 64 == 0
        self.at = at
        self.t = dram(f.m, np.zeros((4, sum(map(len, g)) * self.pages, PAGE), np.uint8), PAGE)

    def side(self, park, first=0, end=None):
        """for a shuffle (p_side.hpp): defines, DRAM tensor; pages first .. end - 1 of a core's"""
        d = dict(SIDE_PARK=1 if park else 2, PK_PAGES=self.pages, PK_FROM=first, PK_TO=end or self.pages, PK_AT=self.at, PK_BYTES=self.bytes)
        return [*d.items()], self.t

    def beside(self, p, park, first, end, risc=0, rows=None):
        """program p, a glue without kernels on data movement core `risc`, with pages first .. end - 1 moved there. rows: common
        arguments and defines of a p_g_rows.cpp, its first kernel, which does it on its own cores"""
        f, w = self.f, side_words(self.f.R)
        d, _ = self.side(park, first, end)
        ks, args = list(p.kernels), [self.t.buffer_address(), 0, 0]
        if rows is not None:
            mine, (c, defs) = GRID[: f.R], rows
            ks[0] = kernel("p_g_rows.cpp", crs(mine), dm(0, 1), {x: [i, w.get(i, 255)] for i, x in enumerate(mine)}, [*c, *args, f.B()], [*defs, *d, ("SIDE_ARGS", len(c))])
            w = {i: v for i, v in w.items() if i >= f.R}
        own = {GRID[i]: [v] for i, v in w.items()}
        ks.append(kernel("p_s_side.cpp", crs(list(own)), dm(risc, 1), own, [f.B(), *args], [*d, ("SIDE_ARGS", 1)]))
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=list(p.cbs))


def side_words(R):
    """{core index: p_side.hpp's word} of the cores that hold a residual"""
    g, n = S.groups(R)
    return {i: q * len(c) + j | j * n << 8 | (j == 0) << 16 for q, c in enumerate(g) for j, i in enumerate(c)}


START = 84  # boundary_table's entry in front of layer 0; 85 + i: behind the i-th engram layer


def constants(hc, m):
    """all boundaries in DRAM, constants.PAGES each: 2 l = after the attention of layer l, 2 l + 1 = after its MLP"""
    b = [boundary_constants(*hc.after(l, attn)) for l in range(42) for attn in (True, False)]
    b += [boundary_constants(np.zeros(3072, np.float32), *hc.start(l, True)) for l in (0, *L.ENGRAM)]
    return dram(m, np.repeat(np.stack(b)[None], 4, 0), PAGE)


# one program for an edge's two exchanges and its boundary, where they have room beside each other: at these chunk sizes. P_FUSE=128,512,2048
# for all, 0 for none. 128: gains nothing in the chain (p_ffuse2)
FUSE = tuple(int(v) for v in os.environ.get("P_FUSE", "512,2048").split(","))


class Edge:
    """between two halves of a layer: the output's parts to the tokens' owners, the boundary, the next normed input to every chip.
    out_at: layout of the output (OUT, tiles of OUTB bytes), ending at `end`, None at the start of the model or behind an engram layer; home: of the next
    matmul's inputs (6 tiles per step), None in front of an engram layer; loads: [(offset, bytes)] of the images the last shuffle brings;
    t: step number. fuse: all of it in one program (device.edge_program): then everything it reads or writes lies apart, from what the
    first exchange sends to what the last one brings"""

    def __init__(self, f, out_at, end, home, t, loads=(), fuse=False):
        self.f, R = f, f.R
        self.fuse = fuse and bool(out_at and home)
        if self.fuse:
            return self._apart(out_at, end, home, t, loads)
        g, n = S.groups(R)
        d = dict(BN=n, BM=len(g[0]), B_RES=f.res, B_PP=f.pp, B_PART=end)
        part = OUTB if out_at else S.T16  # without an output there are zeros
        if part == S.T8:
            d["B_PART8"] = 1
        self.d, self.tab1, self.tab2, self.loads = d, None, None, loads
        f.region(f"B_PART {t}", end, 4 * n * part, t, t + 1)
        for i, (o, b) in enumerate(loads):
            f.region(f"image {i} {t}", o, b, t + 2, t + 2)
        if home:
            f.region(f"next home {t}", home, -(-16 // S.ROWS) * S.per(R) * 6 * 2048, t + 2, t + 3)
            # the table's size does not depend on the places: a first one is made for its length
            pages = S.tables(S.to_all(R, 96, S.boundary(R, 0), S.mm_home(R, 6, home)), f.xyl).shape[2] * 4 // PAGE
            self.scratch = f.top - pages * PAGE - 16 * 4096
            f.region(f"scratch {t + 2}", self.scratch, pages * PAGE + 16 * 4096, t + 2, t + 2)
        # what the first shuffle sends may belong to another Frame's regions: seen here only by what is placed at step t
        source = ("source", min(out_at(r, k)[1] for r in range(R) for k in range(96)) if out_at else end, 0, t, t)
        source = (source[0], source[1], end - source[1], t, t)
        f.regions.append(source)
        rest = dict(B_OUT=n * 2048, B_S=5 * 4096 + (len(g[0]) + 3) // 4 * 4 * 2048, B_WN=n * 4096, B_F=4 * n * 2048, B_V=4 * n * 2048, B_OS=n * 4096, B_X=n * 4096, B_K=4096)
        for k, v in rest.items():
            early = out_at and k in ("B_WN", "B_F", "B_K")  # constants: the shuffle before the boundary brings them
            d[k] = f.fit(f"{k} {t}", v, t if early else t + 1, t + 2 if k == "B_OUT" else t + 1)
        if out_at:
            self.tab1, pages, where = f.table(S.to_owner(R, 96, out_at, S.boundary(R, d["B_PART"], part, part=True), part), S.packet(part))
            at = f.top - pages * PAGE - 16 * 4096
            f.region(f"scratch {t}", at, pages * PAGE + 16 * 4096, t, t)
            self.out, self.most = (self.tab1, pages, CTL, at, (), where), S.packet(part)
        f.regions.remove(source)
        if home:
            self.tab2, self.pages2, self.where2 = f.table(S.to_all(R, 96, S.boundary(R, d["B_OUT"]), S.mm_home(R, 6, home)))
            assert self.scratch + self.pages2 * PAGE + 16 * 4096 <= f.top

    def _apart(self, out_at, end, home, t, loads):
        """the places of a fused edge, steps t to t + 2 as with three programs"""
        f, R = self.f, self.f.R
        g, n = S.groups(R)
        self.loads, last = loads, t + 2
        low = min(out_at(r, k)[1] for r in range(R) for k in range(96))
        f.region(f"source {t}", low, end - low, t, last)
        self.d = d = dict(BN=n, BM=len(g[0]), B_RES=f.res, B_PP=f.pp, B_PART=end)
        if OUTB == S.T8:
            d["B_PART8"] = 1
        self.most = S.packet(OUTB)
        f.region(f"B_PART {t}", end, 4 * n * OUTB, t, last)
        for i, (o, b) in enumerate(loads):
            f.region(f"image {i} {t}", o, b, t, last)
        f.region(f"next home {t}", home, -(-16 // S.ROWS) * S.per(R) * 6 * 2048, t, t + 3)
        make = lambda out: S.both(S.to_owner(R, 96, out_at, S.boundary(R, end, OUTB, part=True), OUTB), S.to_all(R, 96, S.boundary(R, out), S.mm_home(R, 6, home)), f.xyl, g, most=self.most)
        self.pages = make(0).shape[2] * 4 // PAGE  # does not depend on the places
        self.scratch = f.top - self.pages * PAGE - 16 * 4096
        f.region(f"scratch {t}", self.scratch, self.pages * PAGE + 16 * 4096, t, last)
        for k, v in dict(B_OUT=n * 2048, B_S=5 * 4096 + (len(g[0]) + 3) // 4 * 4 * 2048, B_WN=n * 4096, B_F=4 * n * 2048, B_V=4 * n * 2048, B_OS=n * 4096, B_K=4096).items():
            d[k] = f.fit(f"{k} {t}", v, t, last)
        d["B_X"] = d["B_OS"]  # the outputs are read for the last time in front of the second reduction, the next input is written behind it
        x, self.where = S.packed(make(d["B_OUT"]))
        self.tab = dram(f.m, x, PAGE)

    def _side(self, defs=(), park=None, consts=None, index=0):
        """side work of a shuffle: see p_side.hpp"""
        return list(defs), [t.buffer_address() if t is not None else 0 for t in (park, consts)] + [index], side_words(self.f.R)

    def programs(self, consts, index, images=(), park=None, unpark=None):
        """images: tables and constants of what follows, [(DRAM tensor, pages, L1 offset)]; park, unpark: a Park whose residual the last
        shuffle takes to DRAM, the first one brings back"""
        for _, w, at in images:  # the shuffle reads B_OUT while they arrive: their places have to be known when this edge is laid out
            assert any(o <= at and at + image_bytes(w) <= o + b for o, b in self.loads), f"image at {at:#x} was not announced"
        f, l1 = self.f, self.f.st.l1
        if self.fuse:
            assert not (park and unpark)
            d, t = (park or unpark).side(bool(park)) if park or unpark else ([], None)
            side = self._side([("SIDE_CONSTS", 1), *d], t, consts, index)
            p = edge_program(f.st, f.R, self.d, CTL, self.scratch, self.tab, self.pages, self.where, images, side, self.most)
            return [("edge", p, [self.tab, consts, *(i[0] for i in images), *([t] if t is not None else []), l1])]
        out, early = [], self.tab1 is not None
        if early:
            d, t = unpark.side(False) if unpark else ([], None)
            side = self._side([("SIDE_CONSTS", 1), *((k, self.d[k]) for k in ("BN", "B_WN", "B_F", "B_K")), *d], t, consts, index)
            out.append(("shuffle out", shuffle_program(f.st, *self.out, side, self.most), [self.tab1, consts, *([t] if unpark else []), l1]))
        out.append(("boundary", boundary_program(f.st, f.R, self.d, CTL, consts, index, early), [consts, l1]))
        if self.tab2 is not None:
            d, t = park.side(True) if park else ([], None)
            side = self._side(d, t) if park else None
            out.append(("shuffle in", shuffle_program(f.st, self.tab2, self.pages2, CTL, self.scratch, images, self.where2, side), [self.tab2, *(i[0] for i in images), *([t] if park else []), l1]))
        return out


class Oproj:
    """gate x values -> output, OUT; its inputs in mm_home(R, 8, home), its tables at `tables`, loaded from step t0 on"""

    def __init__(self, f, layer0, offs, t, home=IMG + MIMG, tables=IMG, t0=None):
        R = f.R
        P, steps = plan(layer0, ["o_proj"], 8, offs)
        h, o, c = Matmul.sizes(R, P, steps, 8)
        out = home + h if home < IMG + MIMG + o + o // 2 + c else IMG  # behind the inputs, or in front of them
        f.region("tables o", tables, MIMG, t - 1 if t0 is None else t0, t); f.region("home o", home, h, t - 1, t); f.region("out o", out, o, t, t + 1); f.region("buffers o", out + o, c, t, t)  # fmt: skip
        self.f, self.m = f, Matmul(R, P, steps, 8, tables, home, out, out + o, f.xy)
        self.tables = Tables(f, self.m, layer0, offs, lambda l, o: plan(l, ["o_proj"], 8, o))
        self.out = out + o
        self.end = f.region("output o", self.out, o // 4096 * OUTB, t + 1, t + 2)
        if R < 64:
            f.gather("weights o", self.m, t)
        self.glue = f.glue({i: [(0, self.m.rows[x] * self.m.cols, out, 4096, self.out, OUTB, 0, 0)] for i, (x, y) in enumerate(GRID) if self.m.rows[x]}, out=OUT)
        self.out_at = S.mm_out(R, P, self.m.cols, "o_proj", self.out, OUTB)

    def programs(self, weights):
        l1 = self.f.st.l1
        return [("o_proj", self.f.matmul(self.m, weights), [weights, l1]), ("o_proj to bf16", self.glue, [l1, l1])]


class Start:
    """token ids -> four equal streams; then an Edge without output shuffle, with the constants of index 84"""

    def __init__(self, f, edge, emb, t):
        self.f, self.emb, R = f, emb, f.R
        g, n = S.groups(R)
        rm = edge.d["B_PART"] + 4 * n * 2048
        f.region(f"embedding rows {t}", rm, n * 2048, t, t)
        self.ids = dram(f.m, np.zeros((4, PAGE // 4), np.uint32), PAGE)
        rows = {GRID[i]: [r, j * n] for r, q in enumerate(g) for j, i in enumerate(q)}
        at, d = crs(list(rows)), [("BN", n), ("B_PART", edge.d["B_PART"]), ("B_PP", f.pp), ("B_RES", f.res)]
        ks = [kernel("p_t_dm.cpp", at, dm(0, 0), rows, [f.B(), self.ids.buffer_address(), emb.buffer_address()], d), kernel("p_t_c.cpp", at, compute("HiFi4"), {}, [], d)]
        self.program = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[f.cb(0, rm, n * 2048, B16, cores=at), f.cb(1, f.res, n * 4096, F32, cores=at)])

    def tokens(self, ids):
        """[T] ids, padded; chip q has rows q T / 4 .."""
        a = np.zeros((4, 1, 1, PAGE // 4), np.int32)
        a[:, 0, 0, : self.f.T // 4] = np.asarray(ids).reshape(4, -1)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.from_numpy(a), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.f.m, dim=0)), self.ids)

    def programs(self):
        return [("start", self.program, [self.ids, self.emb, self.f.st.l1])]


def engram_constants(w, layers=L.ENGRAM):
    """uint8 [layers * 96, PAGE]: per hidden tile three fp32 tiles of eight vectors (p_e.hpp)"""
    out = np.zeros((len(layers), 96, PAGE), np.uint8)
    for n, l in enumerate(layers):
        p = f"model.layers.{l}.engram_layer."
        g = lambda f: [w(p + f.format(i)).reshape(-1) for i in range(4)]
        z = [np.zeros(3072, np.float32)]
        sets = [g("key_projs.{}.bias") + [w(p + "value_proj.bias").reshape(-1)] + 3 * z, g("norm_key.{}.weight") + g("norm_query.{}.weight"), [w(p + "unified_pre_gamma").reshape(-1)] + g("unified_per_hc_scales.{}") + 3 * z]
        for j, s in enumerate(sets):
            v = np.repeat(np.stack(s).astype(np.float32), 4, 0)  # each vector in 4 equal rows
            out[n, :, j * 4096 : j * 4096 + 4096] = tiles32(v).view(np.uint8)
    return out.reshape(-1, PAGE)


def engram_masks(ids, pad=120002):
    """ids [T] -> uint8 [4, pages, PAGE], the same for all layers: which tokens have rows"""
    R = len(ids) // 32
    m = (np.asarray(ids).reshape(4, R // 4, 32) != pad).astype(np.float32)
    z = np.zeros((4, -(-R // 16), PAGE // 4), np.float32)
    for c in range(4):
        for r in range(R // 4):
            z[c, r // 4, r % 4 * 1024 :][:1024] = planes(np.repeat(m[c, r][None], 4, 0))
    return z.view(np.uint8)


def engram_input(rows, masks):
    """rows: uint16 [R, 48, 1024] tiles of one layer (engram Tables.tiles) -> [4, pages, PAGE]: a chip's 12 columns, then its masks. Always a
    new array: the write to the device may still read it when this is called for the next chunk"""
    R = len(rows)
    size = R * 12 * 2048
    first = -(-size // PAGE)
    out = np.empty((4, first + masks.shape[1], PAGE), np.uint8)
    for c in range(4):
        b = out[c].reshape(-1)
        b[:size].view(np.uint16).reshape(R, 12, 1024)[...] = rows[:, 12 * c : 12 * c + 12]
        b[size : first * PAGE] = 0
        out[c, first:] = masks[c]
    return out


class Engram:
    """in front of the attention of layers 1, 11, 21, 31: added to the residual; an Edge without output shuffle follows. All five
    projections at once, at 2048 tokens one after the other (E, its sums and the value stay in L1)"""

    def __init__(self, f, layer0, offs, t):
        self.f, R = f, f.R
        p, g, n = S.per(R), *S.groups(R)
        self.home, self.g, self.n, self.passes = IMG + MIMG, g, n, []
        sets = [(0, 5)] if R <= 16 else [(m, m + 1) for m in range(5)]
        plans = [plan(layer0, ["engram"], 6, offs, only=(3072 * a, 3072 * b)) for a, b in sets]
        size = [Matmul.sizes(R, P, s, 6) for P, s in plans]
        h, o, c = (max(x) for x in zip(*size))
        self.steps = plans[0][1]
        out = self.home + h
        b16, last = out + o, t + 4 * len(sets)
        f.region("tables e", IMG, MIMG, t, last); f.region("home e", self.home, h, t, last); f.region("out e", out, o, t, last)  # fmt: skip
        f.region("buffers e", b16, c, t, t + 1) if len(sets) == 1 else f.region("buffers e, out e bf16", b16, max(c, o // 2), t, last)
        if len(sets) == 1:
            f.region("out e bf16", b16, o // 2, t + 2, t + 3)
        self.d, at = dict(BN=n, BM=len(g[0]), B_RES=f.res, B_PP=f.pp, B_CTL=CTL), b16 + o // 2
        one = len(sets) == 1
        if not one:  # what stays from pass to pass lies behind all of the matmul
            at = b16 + max(c, o // 2)
        kept = dict(E_VAL=n * 4096, E_SUM=13 * 4096)
        rest = dict(E_C=3 * n * 4096, E_MSG=4096, E_SLOTS=(len(g[0]) + 1) // 2 * 4096, E_RES=8192, E_RET=8192, E_MASK=4096)
        for k, v in ({"E_PART": 4 * (sets[0][1] - sets[0][0]) * n * 2048} | kept).items():
            self.d[k], at = at, f.region(k, at, v, t + 3 if one else t, last)
        self.end = at
        at = at if one else IMG + MIMG  # the matmul's places are free while the gates run
        for k, v in rest.items():
            self.d[k], at = at, at + v
        assert at <= (f.top if one else b16 + max(c, o // 2)) and max(self.end, at) <= f.top, (hex(at), hex(self.end), hex(f.top))
        # names p_b.hpp wants; nothing of the boundary's own code runs here
        self.d.update(B_S=0, B_PART=0, B_WN=0, B_F=0, B_V=0, B_OS=0, B_X=0, B_K=0, B_OUT=0)
        self.end = max(self.end, at)
        for (a, b), (P, steps) in zip(sets, plans):
            m = Matmul(R, P, steps, 6, IMG, self.home, out, out + o, f.xy)
            glue = f.glue({i: [(0, m.rows[x] * m.cols, out, 4096, b16, 2048, 0, 0)] for i, (x, y) in enumerate(GRID) if m.rows[x]})
            at0 = S.mm_out(R, P, m.cols, "engram", b16)
            dst = lambda r, k, c: (g[r % (R // 4)][k % 96 // n], self.d["E_PART"] + ((k // 96 * 4 + c) * n + k % n) * 2048)
            tab, pages, where = f.table(S.to_owner(R, 96 * (b - a), lambda r, k: at0(r, k + 96 * a), dst))
            scratch = f.top - pages * PAGE - 65536
            assert scratch >= (self.d["E_MASK"] + 4096 if one else self.end), (hex(scratch), hex(self.end))
            img = Tables(f, m, layer0, offs, lambda l, o, a=a, b=b: plan(l, ["engram"], 6, o, only=(3072 * a, 3072 * b)))
            self.passes.append((a, b, m, img, glue, shuffle_program(f.st, tab, pages, CTL, scratch, where=where), tab))

    def programs(self, weights, v, consts, index, zero, layer=None, offs=None):
        """v: DRAM tensor of engram_input; consts: of engram_constants, index: which of its layers; zero: B_PART of the edge that follows"""
        f, l1, R, out = self.f, self.f.st.l1, self.f.R, []
        mask = -(-R * 12 * 2048 // PAGE)
        members = {GRID[i]: (j, r, q) for r, q in enumerate(self.g) for j, i in enumerate(q)}
        common = [f.B(), consts.buffer_address(), index, v.buffer_address(), mask]
        for a, b, m, tables, glue, shuffle, tab in self.passes:
            img = tables(layer, offs)
            rt = {(x, y): [i, x * m.per, m.rows[x] if y < self.steps else 0, y] for i, (x, y) in enumerate(GRID)}
            load = kernel("p_e_load.cpp", FULL, dm(1, 0), rt, [f.B(), v.buffer_address(), 1, img[0].buffer_address(), img[1], IMG], [("E_KB", 6), ("E_HOME", self.home)])
            ks, d = [], [*self.d.items(), ("E_ZERO", zero), ("E_M0", a), ("E_M1", b)]
            for root in (True, False):
                mine = [c for c, (j, *_) in members.items() if (j == 0) == root]
                at, e = crs(mine), d + [("ROOT", 1)] * root
                if b == 5:
                    ks.append(kernel("p_e_dm.cpp", at, dm(0, 1), {c: [members[c][0]] + [f.xyl[i][0] | f.xyl[i][1] << 8 for i in members[c][2]] for c in mine}, common, e))
                ks += [kernel("p_e_rd.cpp", at, dm(1, 0), {c: [members[c][0] * self.n, members[c][1]] for c in mine}, common, e),
                       kernel("p_e_c.cpp", at, compute("HiFi4", True, (0,)), {}, common, e)]  # fmt: skip
            gate = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=bcbs(crs(list(members))))
            out += [("engram load", ttnn.ProgramDescriptor(kernels=[load], semaphores=[], cbs=[]), [v, img[0], l1]), ("engram matmul", f.matmul(m, weights), [weights, l1]), ("engram to bf16", glue, [l1, l1]),
                    ("engram shuffle", shuffle, [tab, l1]), ("engram gates" if b == 5 else "engram key", gate, [consts, v, l1])]  # fmt: skip
        return out


class Dense:
    """the MLP of layer 0: gate, up -> y = silu(gate) up -> down"""

    def __init__(self, f, offs, t):
        self.f, R = f, f.R
        p, l1 = S.per(R), f.st.l1
        P1, s1 = plan(0, ["dense_gu"], 6, offs)
        h, o, c = Matmul.sizes(R, P1, s1, 6)
        home1 = IMG + MIMG
        out1 = home1 + h
        f.region("tables d1", IMG, MIMG, t - 1, t); f.region("home d1", home1, h, t - 1, t); f.region("out d1", out1, o, t, t + 1); f.region("buffers d1", out1 + o, c, t, t)  # fmt: skip
        self.m1 = Matmul(R, P1, s1, 6, IMG, home1, out1, out1 + o, f.xy)
        cols = self.m1.cols
        g1 = f.top - p * cols * 2048
        scratch = g1 - 2 * PAGE - 65536
        f.region("glue d1", g1, p * cols * 2048, t + 1, t + 2); f.region("scratch d", scratch, 2 * PAGE + 65536, t + 2, t + 2)  # fmt: skip
        self.glue1 = f.glue({i: [(1, self.m1.rows[x], out1 + j * 4096, cols * 4096, g1 + p * j * 2048, 2048, 0, 0) for j in range(len(P1[y][1]))] for i, (x, y) in enumerate(GRID) if self.m1.rows[x]})
        # any plan with all 3072 outputs gives the places of the second product: o_proj's of this layer
        self.P2, s2 = down_plan(plan(0, ["o_proj"], 8, offs)[0], 6, 114)
        h2, o2, c2 = Matmul.sizes(R, self.P2, s2, 6)
        home2 = IMG + MIMG
        out2 = home2 + h2
        f.region("tables d2", IMG, MIMG, t + 2, t + 3); f.region("home d2", home2, h2, t + 2, t + 3); f.region("out d2", out2, o2, t + 3, t + 4); f.region("buffers d2", out2 + o2, c2, t + 3, t + 3)  # fmt: skip
        self.m2 = Matmul(R, self.P2, s2, 6, IMG, home2, out2, out2 + o2, f.xy)
        self.img1, self.img2 = f.image(self.m1.image), f.image(self.m2.image)
        to, y = S.mm_home(R, 6, home2), []
        for i, (x, gy) in enumerate(GRID):
            for q in range(self.m1.rows[x]):
                for j, (_, hf) in enumerate(P1[gy][1]):
                    half = hf // 108 * 7 + hf % 108 // 16
                    for k in [half // 2] + ([112 + half // 2] if half < 4 else []):  # tiles 112, 113 have no weights: any finite inputs
                        core, off = to(x * p + q, k)
                        y += [(i, g1 + (p * j + q) * 2048 + v * 1024, core, off + half % 2 * 512 + v * 1024, 0) for v in (0, 1)]
        self.shuffle, self.tab, n = f.shuffle([S.merge(y, 512)] * 4, scratch, [(*self.img2, IMG)])
        assert n <= 2 * PAGE + 65536
        self.out = out2 + o2
        self.end = f.region("out d", self.out, o2 // 4096 * OUTB, t + 4, t + 5)
        self.glue2 = f.glue({i: [(0, self.m2.rows[x] * self.m2.cols, out2, 4096, self.out, OUTB, 0, 0)] for i, (x, y) in enumerate(GRID) if self.m2.rows[x]}, out=OUT)
        self.out_at = S.mm_out(R, self.P2, self.m2.cols, "o_proj", self.out, OUTB)

    def images(self):
        return [(*self.img1, IMG)]

    def programs(self, weights, down):
        f, l1 = self.f, self.f.st.l1
        return [("dense 1", f.matmul(self.m1, weights), [weights, l1]), ("glu", self.glue1, [l1, l1]), ("shuffle y", self.shuffle, [self.tab, self.img2[0], l1]), ("dense 2", f.matmul(self.m2, down), [down, l1]), ("dense to bf16", self.glue2, [l1, l1])]


class AttnIn:
    """gate, q_a, kv_a of an attention: outputs behind the attention's control block, tables and inputs behind those"""

    BASE, NAMES = IMG, ["gate", "q_a", "kv_a"]

    def __init__(self, f, layer0, offs, control, t):
        """control: uint32 [110, 1024], or a function of the plan that makes it"""
        self.f, R = f, f.R
        P, steps = plan(layer0, self.NAMES, 6, offs)
        h, o, c = Matmul.sizes(R, P, steps, 6)
        out = self.BASE + 4096
        at = out + o
        at += -at % 4096
        self.home = at + MIMG
        f.region("attention control", self.BASE, 4096, t - 1, t + 1); f.region("out a", out, o, t, t + 1); f.region("tables a", at, MIMG, t - 1, t); f.region("home a", self.home, h, t - 1, t); f.region("buffers a", self.home + h, c, t, t)  # fmt: skip
        self.m = Matmul(R, P, steps, 6, at, self.home, out, self.home + h, f.xy)
        im = np.zeros((110, PAGE), np.uint8)  # reaches into the outputs: loaded before they are made
        im[:, :4096] = np.ascontiguousarray(control(P) if callable(control) else control).view(np.uint8).reshape(110, 4096)
        self.ctl, self.tables = f.image(im, 4096), at
        self.img = Tables(f, self.m, layer0, offs, lambda l, o: plan(l, self.NAMES, 6, o))

    def images(self, layer=None, offs=None):
        return [(*self.ctl, self.BASE), (*self.img(layer, offs), self.tables)]

    def programs(self, weights):
        return [("attention matmul", self.f.matmul(self.m, weights), [weights, self.f.st.l1])]


# the experts' task list with large and small tasks in turns and the smallest at the end, one for each worker (p_x_work.cpp), instead of the
# largest first: at these chunk sizes (nothing gained at 128). P_MIX=2048 for
# one, 0 for none. The sums' last bits depend on it
MIX = tuple(int(v) for v in os.environ.get("P_MIX", "512,2048").split(","))


class Mlp:
    """the MLP half of the layers with experts, for one chunk size. m1.home: matmul 1's inputs, out: the output in bf16"""

    NAMES = ["router", "pre", "shared_gu"]

    def __init__(self, f, layer0, offs):
        self.f, T, R = f, f.T, f.R
        self.beside = None  # the glue programs that move the residual, too
        p = S.per(R)
        X = self.X = IMG
        f.region("shared y", f.yh, p * 6 * 2048, 3, 8)
        low, self.parks = f.top, {}
        if f.parked:
            # the residual goes to DRAM behind matmul 1: first what lies where shared y will be; it comes back behind the experts
            low, n = f.pp, -(-(f.st.size - f.pp) // PAGE)
            y0 = (f.yh - f.pp) // PAGE  # page
            a, b = y0 - 4, y0 // 2
            f.region("residual, parked in glue 2", f.pp, a * PAGE, 0, 4); f.region("residual, parked in glue 1", f.pp + a * PAGE, f.st.size - f.pp - a * PAGE, 0, 2)  # fmt: skip
            f.region("residual, back behind the experts", f.pp, y0 * PAGE, 6, 99); f.region("residual, back in glue 5", f.pp + y0 * PAGE, f.st.size - f.pp - y0 * PAGE, 9, 99)  # fmt: skip
            self.parks = {"glue 1": (True, a, n), "glue 2": (True, 0, a), "sums to bf16": (False, 0, b), "tilize": (False, b, y0), "glue 5": (False, y0, n)}
        W = w_cores()
        self.readers = [c for b in W for c, _ in b]
        self.read_noc = [n for b in W for _, n in b]
        self.workers = [c for c in GRID if c not in self.readers]
        self.send = send_nocs(self.readers, self.workers)
        # step numbers of the regions: 1 matmul 1, 2 glue 1, 3 shuffle 1, 4 glue 2, 5 experts, 6 glue 3, 7 shuffle 2, 8 glue 4 to matmul 3, 9 glue 5
        self.P1, s1 = plan(layer0, self.NAMES, 6, offs)
        self.P2, s2 = plan(layer0, ["post"], 6, offs)
        self.P3, s3 = down_plan(self.P2, 6)
        h, o, c = Matmul.sizes(R, self.P1, s1, 6)
        home1 = IMG + MIMG
        out1, cb1 = home1 + h, home1 + h + o
        f.region("tables 1", IMG, MIMG, 0, 1); f.region("home 1", home1, h, 0, 1); f.region("out 1", out1, o, 1, 2); f.region("buffers 1", cb1, c, 1, 1)  # fmt: skip
        self.m1 = Matmul(R, self.P1, s1, 6, IMG, home1, out1, cb1, f.xy)
        # glue 1: per column one bf16 tile, or score and score + bias (fp32)
        cols = self.m1.cols
        kinds = [[s for s, _ in c] for _, c, _ in self.P1]
        nb, nr = max(sum(k != "router" for k in ks) for ks in kinds), max(sum(k == "router" for k in ks) for ks in kinds)
        assert nr <= 4
        g1 = p * (nb * 2048 + nr * 8192)
        self.g1 = low - g1
        self.scratch = self.g1 - 2 * PAGE - 16 * 4096
        self.bias = -(-(cb1 + c) // 4096) * 4096  # one page: the biases of the core's router columns, loaded before matmul 1
        f.region("glue 1", self.g1, g1, 2, 3); f.region("bias", self.bias, PAGE, 0, 2); f.region("scratch 1", self.scratch, 2 * PAGE + 16 * 4096, 3, 3)  # fmt: skip
        if self.f.R < 64:
            f.gather("weights 1", self.m1, 1)
        where, runs1 = {}, {}
        for i, (x, y) in enumerate(GRID):
            if not self.m1.rows[x]:
                continue
            b = r = 0
            runs1[i] = []
            for j, (seg, hf) in enumerate(self.P1[y][1]):
                src, rows = out1 + j * 4096, self.m1.rows[x]
                if seg == "router":
                    at = self.g1 + p * (nb * 2048 + r * 8192)
                    runs1[i].append((2, rows, src, cols * 4096, at, 4096, self.bias + r * 4096, p * 4096))
                    r += 1
                else:
                    at = self.g1 + p * b * 2048
                    runs1[i].append((0 if seg == "pre" else 1, rows, src, cols * 4096, at, 2048, 0, 0))
                    b += 1
                where[seg, hf, x] = (i, at)
        self.glue1 = f.glue(runs1)
        # experts' map, offsets from X
        per = -(-T // NHOME)
        PACC = XH + per * 3072
        PINB = PACC + T // NR * 6144
        inbox = PINB + 32 * 3072 + 512
        ring = PACC + f.slots * EXPERT
        capt = f.cap // 32 * 48 * 2048
        c0 = -(-ring // 64) * 64
        self.xcb = dict(XRM=c0, X32=c0 + 96 * 1024, OUT=c0 + 96 * 1024 + capt, RMO=c0 + 96 * 1024 + 2 * capt, Y=c0 + 192 * 1024 + 2 * capt)
        self.rring = -(-inbox // 64) * 64
        end = max(self.xcb["Y"] + 4 * 2048, self.rring + 16 * PAGE)
        f.region("experts' tables", X, XIMG, 3, 5); f.region("experts' ids, weights, rows", X + XIMG, PACC - XIMG, 4, 5); f.region("experts", X + PACC, end - PACC, 5, 5)  # fmt: skip
        self.xdefs = dict(PT=T, PCAP=f.cap, PNI=NI, PW=len(self.workers), PSLOTS=f.slots, PXH=XH, PACC=PACC, PINB=PINB, PRING=PACC)
        if os.environ.get("P_BAD_SUM"):  # tests only: a worker reports a wrong sum
            self.xdefs["P_BAD_SUM"] = 1
        self.order = {"MIX": len(self.workers) + 1} if T in MIX else {}  # only for the kernel that makes the list
        # shuffle 1 lands behind the rows: routed inputs [48 bf16], keys and scores [16 fp32 each] of tile row r on core r
        self.u = X + PACC
        ukey, usc, urow = self.u + 48 * 2048, self.u + 48 * 2048 + 65536, self.u + 48 * 2048 + 131072
        f.region("tile rows", self.u, 48 * 2048 + 131072, 3, 4); f.region("untilized", urow, 48 * 2048, 4, 4)  # fmt: skip
        runs = []
        for c in range(4):
            t16, t32, y = [], [], []
            for r in range(R):
                x, q = r // p, r % p
                for (seg, hf, xx), (i, at) in where.items():
                    if xx != x:
                        continue
                    if seg == "pre":
                        t16 += [(i, at + q * 2048, r, self.u + (12 * c + hf // 32) * 2048, hop) for hop in (0, S.ALL)]
                    elif seg == "router":
                        t32 += [(i, at + (d * p + q) * 4096, r, (ukey if d else usc) + (4 * c + hf // 32) * 4096, hop) for d in (0, 1) for hop in (0, S.ALL)]
                    else:  # hf = first gate output of 16: half a tile of y, two faces
                        k, half = hf // 32, hf % 32 // 16
                        core, off = k // 6 % S.ROWS * S.COLS + x, f.yh + (q * 6 + k % 6) * 2048 + half * 512
                        y += [(i, at + q * 2048 + v * 1024, core, off + v * 1024, 0) for v in (0, 1)]
            runs.append(S.merge(t16, 2048) + S.merge(t32, 4096) + S.merge(y, 512))
        coord = np.array([f.xy[c][0] | f.xy[c][1] << 8 for c in GRID + self.readers + self.workers], np.uint32)
        xim = np.zeros((110, XIMG), np.uint8)
        xim[:, 0x7400 : 0x7400 + coord.nbytes] = coord.view(np.uint8)
        xim[:, 0x60] = 1  # C_ONE
        self.ximg = f.image(xim)
        self.shuffle1, self.tab1, n = f.shuffle(runs, self.scratch, [(*self.ximg, X)])
        assert n <= 2 * PAGE + 65536
        self.glue2 = self._glue2(ukey, usc, urow)
        # glue 3: sums to bf16 rows on the adder cores, then tiles on core r
        self.sum16 = X + PINB
        f.region("sums", X + PACC, T // NR * 6144, 6, 6); f.region("sums bf16", self.sum16, T // NR * 3072, 6, 6)  # fmt: skip
        self.v = max(self.sum16 + T // NR * 3072, X + PACC + 192 * 1024)
        f.region("sum rows", self.v, 96 * 1024, 6, 6); f.region("sum tiles", self.v + 96 * 1024, 96 * 1024, 6, 7)  # fmt: skip
        self.glue3a = f.glue({GRID.index(c): [(0, T // NR * 3, X + PACC, 2048, self.sum16, 1024, 0, 0)] for c in self.readers}, tile=(16, 32))
        self.glue3b = self._rows("G_PULL", self.v, self.v + 96 * 1024, self.sum16 - X)
        # shuffle 2 -> four parts of matmul 2's inputs, glue 4 adds them
        h2, o2, c2 = Matmul.sizes(R, self.P2, s2, 6)
        c3 = Matmul.sizes(R, self.P3, s3, 6)[2]
        home2 = IMG + 2 * MIMG
        parts, out2 = home2 + h2, home2 + 5 * h2
        cb2 = out2 + o2
        self.scratch2 = self.v + 192 * 1024
        f.region("tables 2, 3", IMG, 2 * MIMG, 7, 8); f.region("home 2", home2, h2, 8, 8); f.region("parts", parts, 4 * h2, 7, 8); f.region("out 2", out2, o2, 8, 9); f.region("buffers 2, 3", cb2, max(c2, c3), 8, 8); f.region("scratch 2", self.scratch2, PAGE + 65536, 7, 7)  # fmt: skip
        self.m2 = Matmul(R, self.P2, s2, 6, IMG, home2, out2, cb2, f.xy)
        self.m3 = Matmul(R, self.P3, s3, 6, IMG + MIMG, f.yh, out2, cb2, f.xy, keep=True)
        self.img1 = Tables(f, self.m1, layer0, offs, lambda l, o: plan(l, self.NAMES, 6, o))
        self.img2 = Tables(f, self.m2, layer0, offs, lambda l, o: plan(l, ["post"], 6, o))
        self.img3 = f.image(self.m3.image)  # the second copies of down lie at the same places in all layers
        to = S.mm_home(R, 6, 0)
        runs = []
        for c in range(4):
            t = []
            for r in range(R):
                for k in range(48):
                    core, off = to(r, k % 12)
                    t.append((r, self.v + 96 * 1024 + k * 2048, core, parts + c * h2 + off, (k // 12 - c) % 4))
            runs.append(S.merge(t, 2048))
        self.tab2, pages, where = f.table(runs)
        assert pages <= 1
        self.shuffle2 = lambda img: shuffle_program(f.st, self.tab2, pages, CTL, self.scratch2, [(*img, IMG), (*self.img3, IMG + MIMG)], where)
        self.glue4 = f.glue({i: [(3, self.m2.rows[x] * 6, parts, 2048, home2, 2048, h2, 0)] for i, (x, y) in enumerate(GRID) if y < s2 and self.m2.rows[x]}, fmt=B16)
        self.out = cb2
        self.end = f.region("out", self.out, o2 // 4096 * OUTB, 9, 10)
        self.glue5 = f.glue({i: [(0, self.m2.rows[x] * self.m2.cols, out2, 4096, self.out, OUTB, 0, 0)] for i, (x, y) in enumerate(GRID) if self.m2.rows[x]}, out=OUT)
        self.out_at = S.mm_out(R, self.P2, self.m2.cols, "post", self.out, OUTB)

    def images(self, bias, layer=None, offs=None):
        """what the shuffle before matmul 1 has to load; bias: DRAM tensor of bias_image"""
        return [(*self.img1(layer, offs), IMG), (bias, 0x101, self.bias)]

    def _rows(self, mode, rows, tiles, src=0):
        f, at = self.f, crs(GRID[: self.f.R])
        pull = mode == "G_PULL"
        a, b = (rows, tiles) if pull else (tiles, rows)
        cbs = [f.cb(0, a, 96 * 1024, B16, cores=at), f.cb(1, b, 96 * 1024, B16, cores=at)]
        self.rows_args = [f.B() + self.X, src], [*self.xdefs.items(), (mode, 1)]  # common arguments and defines of the last one made
        ks = [kernel("p_g_rows.cpp", at, dm(0, 0 if pull else 1), {GRID[r]: [r] for r in range(f.R)}, *self.rows_args),
              kernel("p_g_tilize.cpp", at, compute("HiFi4"), {}, [], [("G_TILIZE", 1)] if pull else [])]  # fmt: skip
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    def _glue2(self, key, score, rows):
        """untilized expert inputs to their tokens' home cores; the 16 experts of every token to the index cores"""
        f, X, on = self.f, self.X, GRID[: self.f.R]
        top = f.fit("top 16", -(-f.T // NHOME) * 4096, 4, 4) - X
        # the inbox trailers that have to be zero lie in the tile rows of small chunks: cleared there when all have read them
        tr = X + self.xdefs["PINB"] + 32 * 3072
        assert all(a + s <= tr or tr + 512 <= a for n, a, s, *_ in f.regions if n in ("top 16", "untilized", "experts' ids, weights, rows"))
        assert tr >= self.u + 48 * 2048  # nor in what the untilize reads
        shared = tr < self.u + 48 * 2048 + 131072
        p, self.push_args = self._rows("G_PUSH", rows, self.u), self.rows_args
        d = [*self.xdefs.items(), ("G_TOP", top)] + [("G_SHARED", 1)] * shared
        ks = [p.kernels[0], kernel("p_g_top.cpp", FULL, dm(1, 0), {c: [i, c in self.readers] for i, c in enumerate(GRID)}, [f.B() + X, tr - X, key - X, score - X], d)]
        for rows, cores in ((True, on), (False, GRID[self.f.R :])):
            ks.append(kernel("p_g_top_c.cpp", crs(cores), compute("HiFi4"), {c: [GRID.index(c)] for c in cores}, [f.B() + X], d + [("G_ROWS", 1)] * rows))
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=list(p.cbs))

    def experts(self, weights, base):
        """base: byte offset of the experts in a bank"""
        f, X, q = self.f, self.X, self.xcb
        cw, cr, B, half, capt = crs(self.workers), crs(self.readers), f.B() + X, (16, 32), q["OUT"] - q["X32"]
        cbs = [f.cb(0, X + q["XRM"], 96 * 1024, B16, cores=cw), f.cb(1, X + q["X32"], capt, B16, cores=cw), f.cb(5, X + q["OUT"], capt, B16, cores=cw), f.cb(7, X + q["RMO"], 96 * 1024, B16, cores=cw),
               f.cb(2, None, 0, B4, cores=cw), f.cb(9, None, 0, B4, tile=(32, 16), cores=cw), f.cb(10, X + q["Y"], 8192, B16, cores=cw),
               f.cb(1, None, 0, B16, tile=half, cores=cr), f.cb(2, None, 0, F32, tile=half, cores=cr), f.cb(0, X + self.rring, 16 * PAGE, ttnn.uint32, PAGE, cores=cr)]  # fmt: skip
        d, xy = self.xdefs.items(), f.xy
        ks = [kernel("p_x_work.cpp", cw, dm(1, 0), {c: [i] for i, c in enumerate(self.workers)}, [B, *xy[GRID[0]], *xy[GRID[-1]]], [*d, *self.order.items()]),
              kernel("p_x_out.cpp", cw, dm(0, 1), {}, [B], d), kernel("p_x_c2.cpp", cw, compute("HiFi2"), {}, [B], d)]  # fmt: skip
        for no in (0, 1):
            for same in (True, False):
                mine = [k for k in range(32) if self.read_noc[k] == no and (self.send[k] == no) == same]
                if not mine:
                    continue
                at, ra, common = crs([self.readers[k] for k in mine]), {self.readers[k]: [k // 4, k % 4] for k in mine}, [B, weights.buffer_address() + base]
                if same:
                    ks.append(kernel("p_x_serve.cpp", at, dm(1 - no, no), ra, common, d))
                else:
                    ks += [kernel("p_x_read.cpp", at, dm(1 - no, no), ra, common, d), kernel("p_x_send.cpp", at, dm(no, 1 - no), {}, [B], d)]
        ks.append(kernel("p_x_add.cpp", cr, compute("HiFi2"), {c: [len(range(k, f.T, NR)) * 16] for k, c in enumerate(self.readers)}, [B], d))
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    def programs(self, weights, down, expert_base, layer=None, offs=None, park=None):
        """[(name, program, tensors)] for a layer: its image and its shared_down pages in DRAM; park: where the residual waits, if it has to"""
        f, l1, img2 = self.f, self.f.st.l1, self.img2(layer, offs)
        out = [("matmul 1", f.matmul(self.m1, weights), [weights, l1]), ("glue 1", self.glue1, [l1, l1]), ("shuffle 1", self.shuffle1, [self.tab1, self.ximg[0], l1]), ("glue 2", self.glue2, [l1, l1]),
                ("experts", self.experts(weights, expert_base), [weights, l1]), ("sums to bf16", self.glue3a, [l1, l1]), ("tilize", self.glue3b, [l1, l1]), ("shuffle 2", self.shuffle2(img2), [self.tab2, img2[0], self.img3[0], l1]),
                ("add parts", self.glue4, [l1, l1]), ("matmul 2", f.matmul(self.m2, weights), [weights, l1]), ("matmul 3", f.matmul(self.m3, down), [down, l1]), ("glue 5", self.glue5, [l1, l1])]  # fmt: skip
        if park and self.parks:
            if self.beside is None:
                p = {n: q for n, q, _ in out}
                self.beside = {n: park.beside(p[n], *v, risc=n == "tilize", rows=self.push_args if n == "glue 2" else None) for n, v in self.parks.items()}
            out = [(n, self.beside[n], [park.t, *io]) if n in self.beside else (n, q, io) for n, q, io in out]
        return out
