"""Prefill's sliding-window attention (kernels p_k_*): L1 map, weights in the order the kernels read them, program.

Weights per layer and chip: 16 heads x 30 pages of 16 bfp8 tiles: q_b as [32 inputs][8 outputs], then K (6) and V (8) of kv_b as
[outputs][16 latent]. In the last two the outputs are tile rows (SrcB), not as in the decode image. 8.4 MB."""
import numpy as np

from ..weights.wpack import pack

# ttnn is imported by program() only: host-side users must not open the boards
GRID = [(x, y) for y in range(10) for x in range(11)]

T8, T16, T32 = 1088, 2048, 4096
WPAGE, LPAGE, QPAGE, OPAGE, KRPAGE = 16 * T8, 20 * T16, 32 * T16, 8 * T16, 2 * T32
HEAD_PAGES = 30


def shape(R):
    """tile rows of a chunk -> groups of 8 heads' cores, passes, tile rows per group"""
    G, passes = (13, 2) if R > 32 else (6, 1)
    assert passes == 1 or -(-R // -(-R // G)) == G  # in two passes no group may be without rows
    return dict(PK_R=R, PK_PER=-(-R // 11), PK_G=G, PK_PASSES=passes, PK_ATT=-(-R // G))


def l1_map(R, cols, base):
    """offsets from `base` (where the control block is) -> (defines, end). The input block lies right behind the control block."""
    s = shape(R)
    per, att, two = s["PK_PER"], s["PK_ATT"], s["PK_PASSES"] == 2
    d = dict(s, PK_COLS=cols)

    def lay(at, regions):
        for name, size in regions:
            d[name], at = at, at + (size + T32 - 1) // T32 * T32
        return at

    r0, SL, home = 4096, att + 16, 2 * per * OPAGE
    a = lay(r0, [("P_IN", per * cols * T32), ("P_GN", 16 * T16)])  # the raw gates stay until all gates are parked, then K and V come there
    # 1. norms; a core has rows of q_a or of latents, not both
    e0 = lay(a, [("P_QRAW", 2 * 18 * T32), ("P_QN", QPAGE + LPAGE + KRPAGE), ("P_NW", 7 * T32), ("P_ACC", T32), ("P_ZERO", T32), ("P_CHUNK", 64)])
    d.update(P_KRAW=d["P_QRAW"], P_LN=d["P_QN"], P_PRIOR=d["P_QN"] + QPAGE, P_ROPE=d["P_QN"] + 2 * (LPAGE + KRPAGE))
    assert d["P_ROPE"] + 2 * KRPAGE <= d["P_NW"]
    # 2. passes
    c = lay(r0, [("P_K", SL * 6 * T8), ("P_V", SL * 8 * T16), ("P_KR", max(SL * KRPAGE, 2 * QPAGE)), ("P_Q", att * (6 * T16 + 2 * T32))])
    assert d["P_KR"] >= a
    d.update(P_QA=d["P_KR"], P_LAT=d["P_KR"], P_PROD=d["P_KR"] + 2 * 16 * T16)
    assert 3 * (6 * T8 + 8 * T16) <= d["P_Q"] - d["P_PROD"]
    e3 = lay(c, [("P_E", 2 * 17 * T16), ("P_ONES", T16), ("P_SUM", T32), ("P_OUT", 2 * OPAGE), ("P_GATE", 2 * OPAGE)])
    # one pass: the values of a fast core may arrive while a slow one still has weights, so they get a place of their own
    top = max(lay(e3, [("P_HOME", home)]) if two else e3, e0 + 16 * WPAGE, c + 2 * KRPAGE + 16 * WPAGE) + 63 & ~63
    d.update(P_QROPE=c, P_WQ=top - 16 * WPAGE, P_WKV=top - 14 * WPAGE)  # the weights of q are there before the norms are done
    d["PK_LATE"] = min(16, max(0, -(-(e3 - d["P_WQ"]) // WPAGE)))  # so many of the second pass's have to wait for the end of the first
    end = top if two else lay((top + T32 - 1) // T32 * T32, [("P_HOME", home)])
    return d, end


def weights(src, layer):
    """[4 chips, 480, WPAGE] uint8"""
    p = f"model.layers.{layer}.self_attn."
    q, kv = np.array(src(p + "q_b_proj.weight")), np.array(src(p + "kv_b_proj.weight"))
    kt, out = np.ascontiguousarray(kv.T), np.empty((64, HEAD_PAGES, WPAGE), np.uint8)
    for h in range(64):
        out[h, :16] = pack(q, h * 256 + np.arange(256), np.arange(1024), "bfp8").reshape(16, WPAGE)
        out[h, 16:] = pack(kt, np.arange(512), h * 448 + np.arange(448), "bfp8").reshape(14, WPAGE)
    return out.reshape(4, 16 * HEAD_PAGES, WPAGE)


def constants(q_norm, lat_norm, sink):
    """[4 chips, 7, T32]: norm weights as SFPU planes (value of column c in 4 equal rows; 8 hidden tiles per tile), exp(sink) of the chip's heads"""
    w = np.concatenate([q_norm, lat_norm]).astype(np.float32).reshape(6, 8, 32)
    t = np.zeros((6, 4, 16, 16), np.float32)
    for k in range(8):
        for c in range(4):  # columns 16 (c / 2) + c % 2 + 2 lane
            p = 4 * k + c
            t[:, p // 8, p % 8 // 2 * 4 :][:, :4, p % 2 :: 2] = w[:, k, None, c // 2 * 16 + c % 2 : c // 2 * 16 + 16 : 2]
    a = np.zeros((4, 7, T32), np.uint8)
    a[:, :6] = t.reshape(-1).view(np.uint8).reshape(6, T32)
    a[:, 6, :64] = np.exp(np.asarray(sink, np.float32).reshape(4, 16)).view(np.uint8)
    return a


def tiles(x):
    """[32 r, 32 c] -> [r, c, 1024] in face order"""
    r, c = x.shape[0] // 32, x.shape[1] // 32
    return x.reshape(r, 2, 16, c, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(r, c, 1024)


def rope_table(start, T, theta=1e4):
    """[T / 32, KRPAGE / 4] fp32: cos in even, sin in odd columns of each pair of the 64 rotary values"""
    a = np.arange(start, start + T)[:, None] * theta ** (-np.arange(0, 64, 2) / 64)
    return tiles(np.stack([np.cos(a), np.sin(a)], -1).reshape(T, 64)).astype(np.float32).reshape(T // 32, -1)


def control(xy, plan):
    """uint32 [110, 1024]: coordinates of all cores, the core's output tiles of the first matmul"""
    a = np.zeros((110, 1024), np.uint32)
    a[:, 0x400 // 4 : 0x500 // 4] = 0xFFFF  # no tile: columns of a core with fewer than the others
    for i, (x, y) in enumerate(GRID):
        a[i, 0x200 // 4 :][:110] = [xy[c][0] | xy[c][1] << 16 for c in GRID]
        for j, (seg, hf) in enumerate(plan[y][1]):
            a[i, 0x400 // 4 + j] = {"gate": 0, "q_a": 1, "kv_a": 2}[seg] << 8 | hf // 32
    return a


def parked(R):
    """pages and page size of the DRAM tensors that hold rows between the steps (their contents do not outlive the stage)"""
    return dict(qa=(R, QPAGE), lat=(R + 16, LPAGE), kr=(R + 16, KRPAGE), gate=(R * 16, OPAGE), out=(R * 8, OPAGE))


def program(l1, base, defs, t, ring_page, cpage=0, wpage=0, extra=()):
    """l1: the shared L1 tensor, base: offset of the control block in it. t: DRAM tensors w, const, rope (rewritten per chunk), ring, chunk
    (words start, end, slot, ring index; per chunk), and for parking qa, lat, kr, gate, out (sizes: parked()). ring_page: the layer's
    first page in ring, cpage and wpage: the layer's in const and w. The control block must hold control() when the program starts."""
    import ttnn
    from . import device as D

    full = D.FULL

    # no buffer's own memory is ever touched: tiles are addressed explicitly, handshakes only count. So all of them lie on the control block.
    def buf(i, size, **k):
        d = ttnn.cb_descriptor_from_sharded_tensor(i, l1, address_offset=base, total_size=size)
        d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=i, **k)]
        return d

    f = lambda i, d: buf(i, ttnn.Tile((32, 32)).get_tile_size(d), data_format=d, page_size=ttnn.Tile((32, 32)).get_tile_size(d), tile=ttnn.TileDescriptor(ttnn.Tile((32, 32))))
    h = lambda i, n: buf(i, 16 * n, data_format=ttnn.uint32, page_size=16)
    b8, b16, f32 = ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32
    cbs = [f(0, b8), f(1, b16), f(2, f32), f(3, f32), f(4, b16), f(5, f32), f(6, b8)]
    cbs += [h(i, n) for i, n in {7: 4, 8: 4, 9: 16, 10: 1, 11: 2, 12: 2, 13: 3, 14: 1, 15: 1, 16: 2, 17: 2, 18: 2}.items()]
    common = [l1.buffer_address() + base, *(t[k].buffer_address() for k in ("w", "const", "rope", "ring", "qa", "lat", "kr", "gate", "out", "chunk")), ring_page, cpage, wpage]
    rt = {c: [i] for i, c in enumerate(GRID)}
    ds = list(defs.items()) + list(extra)
    ks = [D.kernel("p_k_a.cpp", full, D.dm(1, 0), rt, common, ds), D.kernel("p_k_b.cpp", full, D.dm(0, 1), rt, common, ds), D.kernel("p_k_c.cpp", full, D.compute("HiFi3", dst32=(3,)), rt, common, ds)]
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)


class Fixed:
    """what all chunk sizes share: weights and constants of the layers in DRAM, 8.4 MB per layer and chip"""

    def __init__(self, m, ck, layers):
        from ..weights.image import Source
        from .device import dram

        src, raw = Source(), lambda l, n: ck.raw(f"model.layers.{l}.self_attn.{n}").float().numpy()
        self.w = {l: dram(m, weights(src, l), WPAGE) for l in layers}
        self.const = {l: dram(m, constants(*(raw(l, n) for n in ("q_a_layernorm.weight", "kv_a_layernorm.weight", "learnable_sink_param"))), T32) for l in layers}


class Swa:
    """the sliding-window attention of one chunk size, for the chain (tt/prefill/chain.py). Offsets count from the shared block's address."""

    names, COLS = ("gate", "q_a", "kv_a"), 18

    def __init__(self, m, ck, T, l1, base, layers, rings, page, fixed=None):
        """rings: (decode's ring tensor, rings per layer, its layers in order); page: the chunk page (start, end, slot, ring index);
        fixed: Fixed of another size's object"""
        import torch, ttnn
        from .device import dram, noc

        self.m, self.T, self.l1, self.base, self.rings, self.page = m, T, l1, base, rings, page
        self.R = R = T // 32
        self.fixed = fixed or Fixed(m, ck, layers)
        self.defs, end = l1_map(R, self.COLS, 0)
        self.end, self.home = base + end, base + self.defs["P_HOME"]
        self.xy = {c: noc(m, c) for c in GRID}
        z = lambda n, p: ttnn.from_torch(torch.zeros((1, 1, n, p // 4), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
        self.t = {k: z(*v) for k, v in parked(R).items()}
        self.t["rope"] = dram(m, np.repeat(rope_table(0, T)[None], 4, 0), KRPAGE)

    def control(self, plan):
        assert max(len(c) for _, c, _ in plan) == self.COLS
        return control(self.xy, plan)

    def programs(self, layer, state_only=False):
        """state_only: the values are computed all the same"""
        ring, per, order = self.rings
        t = dict(self.t, w=self.fixed.w[layer], const=self.fixed.const[layer], ring=ring, chunk=self.page)
        return [("swa", program(self.l1, self.base, self.defs, t, order.index(layer) * per * 32), [*t.values(), self.l1])]

    def inputs(self, start, end=None):  # end: for the sparse attention only
        import torch, ttnn

        x = np.repeat(rope_table(start, self.T)[None, None], 4, 0).view(np.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.from_numpy(x), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0)), self.t["rope"])
