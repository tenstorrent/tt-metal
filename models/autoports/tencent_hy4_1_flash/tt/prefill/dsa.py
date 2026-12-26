"""Prefill's sparse attention (kernels p_d*): L1 maps, constants, programs. Stage 1: norms, rope, keys and the state decode reads."""
import numpy as np, ttnn

from ..decode.program import bf16
from . import device as D
from .swa import rope_table, tiles

T16, T32 = 2048, 4096
GROUP, KEYPAGE, PARTPAGE, PTPAGE, QPAGE, KRPAGE, CPAGES = 4608, 2176, 1024, 8192, 32 * T16, 2 * T32, 27
THETA = 1e7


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


def program1(l1, base, defs, t, pool, stride, sub):
    """t: DRAM tensors chunk (chunk_page), const, rope, ropek, qa, hw, gate [tile rows x 64 tiles of the chip's heads]; pool: decode's (latents, keys, token keys, page table); stride: decode's pool_stride"""
    fmt = {0: ttnn.bfloat8_b, 1: ttnn.bfloat16, 2: ttnn.float32, 3: ttnn.float32, 4: ttnn.bfloat16, 5: ttnn.float32, 6: ttnn.bfloat8_b}
    size = lambda d: ttnn.Tile((32, 32)).get_tile_size(d)
    f = lambda i, d: ttnn.CBDescriptor(total_size=size(d), core_ranges=D.FULL, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=size(d), tile=ttnn.TileDescriptor(ttnn.Tile((32, 32))))])
    h = lambda i, n: ttnn.CBDescriptor(total_size=16 * n, core_ranges=D.FULL, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)])
    cbs = [f(i, d) for i, d in fmt.items()] + [h(i, 2) for i in range(7, 12)] + [h(12, 16)]
    common = [l1.buffer_address() + base, *(t[k].buffer_address() for k in ("const", "rope", "ropek")), pool[0].buffer_address() + sub * stride[0], pool[1].buffer_address() + sub * stride[1],
              pool[2].buffer_address(), pool[3].buffer_address(), t["qa"].buffer_address(), t["hw"].buffer_address(), t["gate"].buffer_address(), sub, t["chunk"].buffer_address()]  # fmt: skip

    def build(c):
        rt = {x: [i, c] for i, x in enumerate(D.GRID)}
        ks = [D.kernel("p_d1_a.cpp", D.FULL, D.dm(1, 0), rt, common, defs.items()), D.kernel("p_d1_b.cpp", D.FULL, D.dm(0, 1), rt, common, defs.items()), D.kernel("p_d1_c.cpp", D.FULL, D.compute("HiFi4", dst32=(3,)), rt, common, defs.items())]
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    return D.per_chip(build)
