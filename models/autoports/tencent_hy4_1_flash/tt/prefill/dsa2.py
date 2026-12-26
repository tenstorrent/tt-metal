"""Prefill's sparse attention, stage 2 (kernels p_d2_*): index queries, scores, the best 511 earlier groups of every token."""
import numpy as np, ttnn

from ..weights.wpack import pack
from . import device as D, shuffle as S
from .dsa import buffers

T8, T16, T32 = 1088, 2048, 4096
XS, LISTPAGE, KEYPAGE, WPAGE, KSLOTS, PRIOR, SCR = 3136, 1088, 2176, 16 * T8, 6, 511, 12


def shape(R):
    team = 110 // R
    return team, -(-32 // team)


def l1_map(R, pages=1):
    """Offsets from the stage's base -> (defines, end, scratch of the shuffle). `pages`: of the shuffle's table per core"""
    team, perq = shape(R)
    pi = max(80 // team, 1)  # score tiles of each member in a portion
    port = pi * team
    d = dict(PD_R=R, PD_PI=pi, PD_SCR=SCR)

    def lay(at, regions):
        for name, size in regions:
            d[name], at = at, at + (size + T32 - 1) // T32 * T32
        return at

    # scores lie where the inputs of the queries were: scoring starts when all queries are made, on every core of the team. What
    # the shuffle needs lies there as well: it starts when all chips have entered it
    a = lay(4096, [("P_QN", 32 * T16), ("P_WQ", 2 * 8 * WPAGE), ("P_ROPE", 2 * T32)])
    b = lay(4096, [("P_SC", SCR * T32), ("P_SCIN", perq * port * 128)])
    c = lay(4096, [("P_SHUF", pages * 16384 + 16 * 4096)])
    e = lay(max(a, b, c), [("P_IQ", 64 * T16), ("P_ONES", 16 * T16), ("P_HW", T32), ("P_WT", 16 * T32), ("P_PT", 8192), ("P_KRAW", 4 * KEYPAGE), ("P_KEYS", KSLOTS * 4 * T8)])
    lay(max(a, b, c), [("P_LIST", perq * LISTPAGE)])  # second program
    return d, lay(e, [("P_SORT", 10 * (PRIOR + port * 32)), ("P_EX", 4 * perq * XS)])


def weights(src, layer):
    """[128, WPAGE]: the index query projection of all 16 heads, 8 pages each, [32 inputs][4 outputs] bfp8 tiles"""
    w = np.array(src(f"model.layers.{layer}.self_attn.compressed_indexer.query_projection.weight"))
    return np.concatenate([pack(w, h * 128 + np.arange(128), np.arange(1024), "bfp8").reshape(8, WPAGE) for h in range(16)])


def ones():
    """[16, T16]: tile h has ones in row h"""
    a = np.zeros((16, 4, 16, 16), np.uint16)
    for h in range(16):
        a[h, :2, h] = 0x3F80
    return np.ascontiguousarray(a).reshape(16, -1)


def exchange(R, defs, xy, base=0):
    """shuffle table: every chip's lists to the same place on the other chips"""
    team, perq = shape(R)
    runs = []
    for c in range(4):
        v = []
        for r in range(R):
            for j in range(-(-32 // perq)):
                n = min(perq, 32 - j * perq) * XS
                for o in range(0, n, S.PKT):
                    a = base + defs["P_EX"] + c * perq * XS + o
                    v.append((r * team + j, a, r * team + j, a, S.ALL, min(S.PKT, n - o)))
        runs.append(v)
    return S.tables(runs, xy)


def programs(st, base, defs, t, pool, stride, sub, row0=0):
    """[program a, program b]; t: DRAM tensors chunk, qa, hw, wq, rope, ones, sel. Between them the shuffle with `exchange`'s table"""
    fmt = {0: ttnn.bfloat8_b, 1: ttnn.bfloat16, 2: ttnn.float32, 3: ttnn.float32, 4: ttnn.bfloat16, 5: ttnn.float32, 6: ttnn.bfloat8_b}
    cbs = buffers(st.l1, base, fmt, {7: 1, 8: 2, 9: 16, 10: 1, 11: 1, 12: KSLOTS, 13: SCR})
    common = [st.l1.buffer_address() + base, *(t[k].buffer_address() for k in ("qa", "hw", "wq", "rope", "ones")), pool[1].buffer_address() + sub * stride[1], pool[3].buffer_address(), t["sel"].buffer_address(), t["chunk"].buffer_address(), row0]

    def build(c, second):
        rt = {x: [i, c] for i, x in enumerate(D.GRID)}
        k = lambda src, cfg: D.kernel(src, D.FULL, cfg, rt, common, defs.items())
        if second:
            return ttnn.ProgramDescriptor(kernels=[k("p_d2_m.cpp", D.dm(0, 1))], semaphores=[], cbs=[])
        return ttnn.ProgramDescriptor(kernels=[k("p_d2_a.cpp", D.dm(1, 0)), k("p_d2_b.cpp", D.dm(0, 1)), k("p_d2_c.cpp", D.compute("HiFi4", dst32=(3,)))], semaphores=[], cbs=cbs)

    return [D.per_chip(lambda c: build(c, False)), D.per_chip(lambda c: build(c, True))]
