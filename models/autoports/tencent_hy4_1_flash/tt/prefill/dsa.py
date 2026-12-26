"""Prefill's sparse attention (kernels p_d*): L1 maps, constants, programs. Stage 1: norms, rope, keys and the state decode reads."""
import numpy as np, torch, ttnn

from ..decode.program import bf16
from . import device as D
from .swa import rope_table, tiles

T16, T32 = 2048, 4096
GROUP, KEYPAGE, PARTPAGE, PTPAGE, QPAGE, KRPAGE, CPAGES = 4608, 2176, 1024, 8192, 32 * T16, 2 * T32, 27
THETA, PRIOR = 1e7, 511  # PRIOR: groups a token attends to besides its own (p_d2.hpp)


def l1_map(R, cols):
    """stage 1: offsets from the stage's base (control block) -> (defines, end). The matmul's output block lies right behind it."""
    per = -(-R // 11)
    d, at = dict(PD_R=R, PD_PER=per, PD_COLS=cols), 4096
    for name, size in (("P_IN", per * cols * T32), ("P_QRAW", 32 * T32), ("P_KRAW", 23 * T32), ("P_QN", QPAGE), ("P_LN", 18 * T16), ("P_CONST", CPAGES * T32), ("P_ROPE", KRPAGE), ("P_ROPEK", KRPAGE),
                       ("P_GN", 16 * T16), ("P_ACC", T32), ("P_ZERO", T32), ("P_TK", 4 * T16), ("P_PV", 4 * T32), ("P_PG", 4 * T32), ("P_PO", 4 * T32), ("P_HW", T32), ("P_PAGE", 2 * GROUP + PARTPAGE), ("P_KEYPG", KEYPAGE), ("P_KEYOUT", KEYPAGE), ("P_PT", 128)):  # fmt: skip
        d[name], at = at, at + (size + T32 - 1) // T32 * T32
    return d, at


def planes(w):
    """[8 n, 32] norm weights of 8 n hidden tiles -> [n, 1024]: SFPU planes, value of a column in 4 equal rows"""
    w = np.asarray(w, np.float32).reshape(-1, 8, 32)
    t = np.zeros((len(w), 4, 16, 16), np.float32)
    for k in range(8):
        for c in range(4):
            p = 4 * k + c
            t[:, p // 8, p % 8 // 2 * 4 :][:, :4, p % 2 :: 2] = w[:, k, None, c // 2 * 16 + c % 2 : c // 2 * 16 + 16 : 2]
    return t.reshape(len(w), 1024)


def constants(w):
    """w(name) -> fp32 weight of the layer's attention. uint8 [CPAGES, T32]: norms (q 4 tiles, latent 2, token key and key 1), biases
    of the 4 places, value and gate projection as in1 of token keys @ W"""
    c = "compressed_indexer."
    a = planes(np.concatenate([w("q_a_layernorm.weight"), w("kv_a_layernorm.weight"), w(c + "token_key_norm.weight"), w(c + "key_norm.weight")]))
    ape = tiles(np.tile(w(c + "intra_group_ape"), (8, 1)).astype(np.float32))[0]
    m = np.stack([bf16(tiles(np.ascontiguousarray(w(c + n).T))) for n in ("key_value_projection.weight", "key_gate_projection.weight")])
    return np.concatenate([np.ascontiguousarray(x).reshape(-1).view(np.uint8) for x in (a, ape, m)]).reshape(CPAGES, T32)


def ropes(start, T):
    """angles of the tokens, and of the first token of each row's group: two [T / 32, KRPAGE / 4]"""
    r = rope_table(start, T, THETA)
    x = r.reshape(T // 32, 2, 2, 2, 16, 16)
    return r, np.repeat(x[:, :, :, :, ::4], 4, 4).reshape(T // 32, -1)


def control(xy, plan):
    a = np.zeros((110, 1024), np.uint32)
    for i, (x, y) in enumerate(D.GRID):
        a[i, 0x200 // 4 :][:110] = [xy[c][0] | xy[c][1] << 16 for c in D.GRID]
        for j, (seg, hf) in enumerate(plan[y][1]):
            a[i, 0x600 // 4 + j] = {"gate": 3, "q_a": 1, "kv_a": 2}[seg] << 8 | hf // 32
    return a


def chunk_page(start, end, slot):
    """uint32 [1024]: what differs from chunk to chunk, read by all stages"""
    a = np.zeros(1024, np.uint32)
    a[:3] = start, end, slot
    return a


def buffers(l1, base, tiles_, shakes):
    """circular buffers {index: tile format} and handshakes {index: count}, all on the control block: the kernels address tiles
    explicitly and only count with the handshakes, so no buffer's own memory is ever touched"""

    def buf(i, size, **k):
        d = ttnn.cb_descriptor_from_sharded_tensor(i, l1, address_offset=base, total_size=size)
        d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=i, **k)]
        return d

    tile = ttnn.Tile((32, 32))
    size = tile.get_tile_size
    return [buf(i, size(d), data_format=d, page_size=size(d), tile=ttnn.TileDescriptor(tile)) for i, d in tiles_.items()] + [buf(i, 16 * n, data_format=ttnn.uint32, page_size=16) for i, n in shakes.items()]


def program1(l1, base, defs, t, pool, stride, sub):
    """t: DRAM tensors chunk (chunk_page), const, rope, ropek, qa, hw, gate [tile rows x 64 tiles of the chip's heads]; pool: decode's (latents, keys, token keys, page table); stride: decode's pool_stride"""
    fmt = {0: ttnn.bfloat8_b, 1: ttnn.bfloat16, 2: ttnn.float32, 3: ttnn.float32, 4: ttnn.bfloat16, 5: ttnn.float32, 6: ttnn.bfloat8_b}
    cbs = buffers(l1, base, fmt, {**{i: 2 for i in range(7, 12)}, 12: 16})
    common = [l1.buffer_address() + base, *(t[k].buffer_address() for k in ("const", "rope", "ropek")), pool[0].buffer_address() + sub * stride[0], pool[1].buffer_address() + sub * stride[1],
              pool[2].buffer_address(), pool[3].buffer_address(), t["qa"].buffer_address(), t["hw"].buffer_address(), t["gate"].buffer_address(), sub, t["chunk"].buffer_address()]  # fmt: skip

    def build(c):
        rt = {x: [i, c] for i, x in enumerate(D.GRID)}
        ks = [D.kernel("p_d1_a.cpp", D.FULL, D.dm(1, 0), rt, common, defs.items()), D.kernel("p_d1_b.cpp", D.FULL, D.dm(0, 1), rt, common, defs.items()), D.kernel("p_d1_c.cpp", D.FULL, D.compute("HiFi4", dst32=(3,)), rt, common, defs.items())]
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    return D.per_chip(build)


def same(m, a, page):
    """the same pages on every chip"""
    a = np.ascontiguousarray(a)
    return D.dram(m, np.repeat(a.reshape(1, -1, page // a.itemsize), 4, 0), page)


class Fixed:
    """what the attentions of all chunk sizes share in DRAM: 19 MB per layer and chip"""

    def __init__(self, m, ck, layers, stop=41):
        """stop: the layer of which only the state is needed"""
        from ..weights.image import Source
        from . import dsa2, dsa3

        src = Source()
        w = lambda l: lambda k: ck.raw(f"model.layers.{l}.self_attn.{k}").float().numpy()
        self.const = {l: same(m, constants(w(l)), T32) for l in layers}
        rest = [l for l in layers if l != stop]
        self.wq = {l: same(m, dsa2.weights(src, l), dsa2.WPAGE) for l in rest}
        self.wa = {l: same(m, dsa3.weights(src, l), dsa3.WPAGE) for l in rest}
        self.sink = {l: D.dram(m, dsa3.sinks(w(l)("learnable_sink_param").reshape(32)), 64) for l in rest}


class Dsa:
    """The sparse attention of one chunk size, for chain.Chain: from gate, q_a, kv_a of the first matmul to gate x values, and the state
    that decode reads. Chunks begin at a multiple of 256; start + T is at most `reach`."""

    def __init__(self, m, ck, T, l1, base, layers, pool, page, fixed=None, reach=1 << 20):
        """pool: decode's program, or an object with its pool (latents, keys, token keys, page table), pool_stride and dsa (the layers
        in the pool, in order). page: the chunk page. fixed: a Fixed that other chunk sizes use too"""
        from ..weights import image as I
        from . import dsa2, dsa3, plan as PL, shuffle as S

        self.m, self.T, self.R, self.base, self.reach, self.pool = m, T, T // 32, base, reach, pool
        self.st, self.fix = D.Stage(m, 0, l1), fixed or Fixed(m, ck, layers)
        self.xy = {c: D.noc(m, c) for c in D.GRID}
        xy = [self.xy[c] for c in D.GRID]
        P, _ = PL.plan(layers[0], ["gate", "q_a", "kv_a"], 6, I.offsets(layers[0]))
        self.d1, e1 = l1_map(self.R, max(len(q) for _, q, _ in P))

        # stages 2 and 3 take at most 16 tile rows at a time
        self.passes = list(range(0, self.R, 16))
        Rp = min(self.R, 16)
        # the shuffles count in the frame's words at the start of the block, which nobody resets

        def mapped(exchange, l1_map_, program):  # the size of the shuffle's table is part of the map
            for pages in (1, 2, 3, 4):
                d, e = l1_map_(pages)
                a = [exchange(d, r) for r in self.passes]
                if max(v.shape[2] for v in a) * 4 <= pages * 16384:
                    return d, e, program(a, base + d["P_SHUF"])
            raise AssertionError("the shuffle's table is too large")

        def lists(a, at):  # one table for all passes, and the same without any run, for chunks that need no lists (inputs)
            assert all((v == a[0]).all() for v in a)
            none = a[0].copy()
            none[:, :, :3] = 0
            (full, where), pages = S.packed(a[0]), a[0].shape[2] * 4 // S.PAGE
            empty = np.zeros_like(full).reshape(4, -1)
            for i, (page, off, n) in where.items():
                empty[:, page * S.PAGE + off :][:, :n] = np.ascontiguousarray(none[:, i, : n // 4]).view(np.uint8)
            self.lists, self.sent = {True: full, False: empty.reshape(full.shape)}, True
            t = D.dram(m, full, S.PAGE)
            return [(t, D.shuffle_program(self.st, t, pages, 0, at, where=where))] * len(a)

        def parts(a, at):
            ts = [D.dram(m, v, S.PAGE) for v in a]
            return [(t, D.shuffle_program(self.st, t, v.shape[2] * 4 // S.PAGE, 0, at)) for t, v in zip(ts, a)]

        self.d2, e2, self.s2 = mapped(lambda d, r: dsa2.exchange(Rp, d, xy, base), lambda pages: dsa2.l1_map(Rp, pages), lists)
        self.d3, e3, self.s3 = mapped(lambda d, r: dsa3.exchange(Rp, d, xy, base, r), lambda pages: dsa3.l1_map(Rp, reach, pages, self.R), parts)
        if len(self.passes) > 1:  # stage 2 of a later pass must not reach into the output of the first
            assert e2 <= self.d3["P_HOME"]
        self.home, self.end, self.ends = base + self.d3["P_HOME"], base + max(e1, e2, e3), (e1, e2, e3)
        z = lambda pages, size: same(m, np.zeros((pages, size // 4), np.uint32), size)
        R = self.R
        self.t = dict(chunk=page, rope=z(R, KRPAGE), ropek=z(R, KRPAGE), qa=z(R * 32, T16), hw=z(R, T32), gate=z(R * 64, T16), sel=z(T, dsa2.LISTPAGE))

    def control(self, plan):
        return control(self.xy, plan)

    def _put(self, a, t):
        """[4, pages, bytes] -> the DRAM tensor t, in order with the programs: a chunk that still runs does not see it"""
        x = np.ascontiguousarray(a).view(np.int32).reshape(4, 1, -1, a.shape[-1] * a.itemsize // 4)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.from_numpy(x), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0)), t)

    def inputs(self, start, end=None):
        """host work per chunk: the rotary tables, and whether the chips send each other their lists. A token before position 2048 attends to
        every group before its own, so a chunk that ends there needs none (p_d2_m.cpp does not look at them). end: None for start + T"""
        end = end or start + self.T
        assert start % 256 == 0 and start < end <= start + self.T <= self.reach
        for k, a in zip(("rope", "ropek"), ropes(start, self.T)):
            self._put(np.repeat(np.ascontiguousarray(a, np.float32).reshape(1, -1, KRPAGE // 4), 4, 0), self.t[k])
        send = end > 4 * (PRIOR + 1)
        if send != self.sent:
            self._put(self.lists[send], self.s2[0][0])
            self.sent = send

    def programs(self, layer, state_only=False):
        from . import dsa2, dsa3

        f, p, stride, sub, l1 = self.fix, self.pool.pool, self.pool.pool_stride, self.pool.dsa.index(layer), self.st.l1
        t = dict(self.t, const=f.const[layer])
        out = [("keys and state", program1(l1, self.base, self.d1, t, p, stride, sub), [*t.values(), *p, l1])]
        if state_only:
            return out
        t.update(wq=f.wq[layer], wa=f.wa[layer], sink=f.sink[layer])
        io = [*t.values(), *p, l1]
        for n, r in enumerate(self.passes):
            a, b = dsa2.programs(self.st, self.base, self.d2, t, p, stride, sub, r)
            c, d = dsa3.programs(self.st, self.base, self.d3, t, p, stride, sub, self.home, r)
            (t2, s2), (t3, s3) = self.s2[n], self.s3[n]
            out += [("scores", a, io), ("lists", s2, [t2, l1]), ("choice", b, io), ("sparse attention", c, io), ("parts", s3, [t3, l1]), ("sum of parts", d, io)]
        return out
