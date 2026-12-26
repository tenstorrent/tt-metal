"""Prefill's sparse attention, stage 3 (kernels p_d3_*): attention over the chosen groups' latents, 32 heads on every chip, the
chips' sums added at the owner of the head, times the gate -> o_proj's input as shuffle.mm_home(R, 8, off) places it."""
import numpy as np, ttnn

from ..weights.wpack import pack
from . import device as D, shuffle as S
from .dsa import buffers

T8, T16, T32 = 1088, 2048, 4096
SETS, BT, WP, WPAGE, PART, LISTPAGE = 3, 19, 30, 16 * T8, 9 * T16, 1088


def head_core(s, h):
    """core index of head h in set s (Role in p_d3.hpp)"""
    if s < 2:
        return (s * 4 + h // 8) * 11 + h % 8
    return (8 + h // 8) * 11 + h % 8 if h < 16 else (h - 16) // 2 * 11 + 8 + h % 2


def l1_map(R, reach, pages=1, rows_all=None):
    """offsets from the stage's base -> (defines, end). reach: the largest end of a chunk. rows_all: tile rows of the
    whole chunk, if a program serves only R of them"""
    several = (rows_all or R) > R  # the output has to outlive the passes: a place of its own, and smaller halves to make room for it
    per, rows, half = -(-(rows_all or R) // 11), -(-R // SETS), 2 if several else 4 if R <= 4 else 3
    groups = -(-reach // 16) + 2
    d = dict(PD_R=R, PD_PER=per, PD_HALF=half, S_GROUPS=groups)
    d["S_JOINN"] = -(-min(groups, 32 * 511 + 2) // 16) * 16  # groups that a row's tokens can want on one chip
    d["S_JOINB"] = 64 + -(-d["S_JOINN"] * 6 // 64) * 64

    def lay(at, regions):
        for name, size in regions:
            d[name], at = at, at + (size + T32 - 1) // T32 * T32
        return at

    ring = lay(4096, [("P_RING", 2 * half * BT * T16)])
    a = lay(ring, [("P_W", WP * WPAGE), ("P_QN", 32 * T16), ("P_ROPE", 2 * T32), ("P_ONES", T16), ("P_Q", 6 * T16), ("P_QV", 18 * T16), ("P_E", half * T16), ("P_N", 17 * T32)])
    s = lay(ring, [("S_PT", 8192), ("S_MASK", groups * 4), ("S_LISTS", 32 * LISTPAGE), ("S_ZERO", 128), ("S_JOIN", 3 * d["S_JOINB"])])
    # the shuffle starts when all chips have entered it: what it needs and what arrives lies over the first program's buffers
    c = lay(4096, [("P_GATE", 16 * T16), ("P_REC", T32), ("P_TMP", T32), ("P_SHUF", pages * 16384 + 16 * 4096), ("P_SUM", per * 4 * PART)]
            + ([] if several else [("P_HOME", per * 8 * T16)]))
    return d, lay(max(a, s, c), [("P_PART", rows * PART)] + ([("P_HOME", per * 8 * T16)] if several else []))


def weights(src, layer):
    """[32 heads x 30, WPAGE] bfp8 tiles: q_b [32 inputs][8 outputs], kv_b's K transposed [6 outputs][16 latents], V [16 latents][8]"""
    p = f"model.layers.{layer}.self_attn."
    q, kv = np.array(src(p + "q_b_proj.weight")), np.array(src(p + "kv_b_proj.weight"))
    kt, out = np.ascontiguousarray(kv.T), np.empty((32, WP, WPAGE), np.uint8)
    for h in range(32):
        out[h, :16] = pack(q, h * 256 + np.arange(256), np.arange(1024), "bfp8").reshape(16, WPAGE)
        out[h, 16:22] = pack(kt, np.arange(512), h * 448 + np.arange(192), "bfp8").reshape(6, WPAGE)
        out[h, 22:] = pack(kv, h * 448 + 192 + np.arange(256), np.arange(512), "bfp8").reshape(8, WPAGE)
    return out.reshape(-1, WPAGE)


def sinks(sink):
    """[4 chips, 16]: exp(sink) of the chip's 8 heads"""
    a = np.zeros((4, 16), np.float32)
    a[:, :8] = np.exp(np.asarray(sink, np.float64).reshape(4, 8))
    return a


def exchange(R, defs, xy, base=0, row0=0):
    """shuffle table: every chip's part of (row, head) to the core that owns it, the four chips' parts side by side"""
    per, runs = defs["PD_PER"], []
    for c in range(4):
        v = []
        for r in range(R):
            for h in range(32):
                s, d = head_core(r % SETS, h), h % 8 * 11 + (row0 + r) // per
                for o in range(0, PART, S.PKT):
                    v.append((s, base + defs["P_PART"] + r // SETS * PART + o, d, base + defs["P_SUM"] + ((row0 + r) % per * 4 + c) * PART + o, (h // 8 - c) % 4, min(S.PKT, PART - o)))
        runs.append(v)
    return S.tables(runs, xy)


def programs(st, base, defs, t, pool, stride, sub, out, row0=0):
    """[program a, program b]; t: DRAM tensors chunk, qa, rope, wa (weights), sel, gate, sink. out: offset of o_proj's input from
    the L1 tensor's start. Between them the shuffle with `exchange`'s table"""
    fmt = {0: ttnn.bfloat8_b, 1: ttnn.bfloat16, 2: ttnn.float32, 3: ttnn.float32, 4: ttnn.bfloat16, 5: ttnn.float32, 6: ttnn.bfloat8_b, 12: ttnn.bfloat16}
    cbs = buffers(st.l1, base, fmt, {7: 2, 8: 1, 9: 2, 10: 1, 11: 2, 13: 2})
    common = [st.l1.buffer_address() + base, *(t[k].buffer_address() for k in ("chunk", "qa", "rope", "wa")), pool[0].buffer_address() + sub * stride[0], pool[3].buffer_address(), *(t[k].buffer_address() for k in ("sel", "gate", "sink")), out - base, row0]
    heads = [divmod(i, 11)[::-1] for i in sorted(head_core(s, h_) for s in range(SETS) for h_ in range(32))]
    rest = [q for q in D.GRID if q not in heads]
    HC, RC = D.crs(heads), D.crs(rest)

    def build(c, second):
        rt = lambda cores: {x: [D.GRID.index(x), c] for x in cores}
        k = lambda src, cores, rng, cfg: D.kernel(src, rng, cfg, rt(cores), common, defs.items())
        if second:
            ks = [k("p_d3_o.cpp", D.GRID, D.FULL, D.dm(1, 0)), k("p_d3_oc.cpp", D.GRID, D.FULL, D.compute("HiFi4", dst32=(3,)))]
        else:
            ks = [k("p_d3_s.cpp", rest, RC, D.dm(1, 0)), k("p_d3_j.cpp", rest, RC, D.dm(0, 1)), k("p_d3_a.cpp", heads, HC, D.dm(1, 0)), k("p_d3_b.cpp", heads, HC, D.dm(0, 1)), k("p_d3_c.cpp", heads, HC, D.compute("HiFi4", dst32=(3,)))]
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    return [D.per_chip(lambda c: build(c, False)), D.per_chip(lambda c: build(c, True))]
