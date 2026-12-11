# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Decode head as ONE fused program per chip (doc/MK_DESIGN.md "Decode head"; kernels/stages/head.hpp):

  final mixer (GR read, no inject) -> x [B, 2048] -> LM head (vocab-split: chip c rows [62080 c, 62080 (c + 1)), bf8,
  fp32 logits to the "hd" cores) -> per-core top-32 (2 RISCs x half the tiles) -> per-user merge (merge core u % M)
  -> candidate exchange -> sampling (identical on every chip) -> next-step input: state row (token, position, n-gram
  context) and r <- embed[token] repeated over the 4 branches (r = the GrStream the next layer-0 program reads).

Candidate exchange = the fabric all-reduce stage used as an all-gather: chip c's merged candidates (per user 32 x
(key 4 bytes, local id 2 bytes), each byte a bf16 integer 0..255) are the x [B, 512] of a FarMatvec whose weight on
chip c is the placement matrix W_c[j, 512 c + j] = 1 (bf8: 0 / 1 exact, HiFi4: bf16 x exact), so chip c's partial
holds its candidates in columns 512 c .. 512 c + 191 and zeros elsewhere; the all-reduce (fp32 sum of one value and
three zeros, RNE to bf16) is exact and bitwise identical on every chip. Cost: a 1 MB matvec + one [B, 2048] all-reduce,
no new fabric code.

Decode state (DRAM [32, 16] u32 row-major, page = one user's row, replicated; the head program reads and writes it,
the PLE stage reads TOK / CTX, attention reads POS): STATE_* below.
Sampling (per user, depends only on the user's own row: batch-invariant): k = min(top_k, 32) (top_k 0 -> 32);
temperature 0 (or negative) -> greedy (largest logit, ties -> lower id); else p_i ~ 2^((l_i - l_0) / T log2 e) in Q31
fixed point (a 257-entry 2^-x table + linear interpolation, rel. err ~1e-5), top-p keeps the prefix whose preceding
mass < top_p (vLLM / HF rule), u = 24-bit counter-based hash of (seed 64 bit, position): token = first i with cumulative
mass > u * kept mass.
"""

from __future__ import annotations

import os
import struct

import torch

import ttnn

from .builder import TILE, Call, Stage
from .far_stage import ArOut, FabricAllReduceStage, FarMatvec
from .gr_stage import GrWeights, add_gr_read
from .matvec import Matvec, OutL1, XFeed

VOCAB, VCHIP, NCHIP, H = 248320, 62080, 4, 2048
KC = 32
EOS = 248044
STATE_WORDS = 16
S_TOK, S_POS, S_CTX0, S_CTX1, S_SEED_LO, S_SEED_HI, S_TEMP, S_TOPK, S_TOPP, S_LAST, S_NKEEP, S_RNG = range(12)
SCR_BYTES = 16384
TL_BYTES = 3 * 2 * 8 * 256 + 64  # head.hpp TL_BYTES: TRISC top-k heaps / lists / ready words


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def key_of(bits: torch.Tensor) -> torch.Tensor:
    """fp32 bit patterns (int64) -> order-preserving uint32 keys (as int64)"""
    bits = bits & 0xFFFFFFFF
    return torch.where(bits >= 0x80000000, (~bits) & 0xFFFFFFFF, bits | 0x80000000)


def bits_of(key: torch.Tensor) -> torch.Tensor:
    return torch.where(key >= 0x80000000, key ^ 0x80000000, (~key) & 0xFFFFFFFF)


def f32_of_bits(bits: torch.Tensor) -> torch.Tensor:
    b = bits.to(torch.int64)
    b = torch.where(b >= 0x80000000, b - (1 << 32), b).to(torch.int32)
    return b.view(torch.float32)


# ---------------------------------------------------------------------------------------------------------------------
class DecodeState:
    """per-user decode state rows [32, STATE_WORDS] u32 in DRAM (replicated; every chip updates its copy identically)"""

    def __init__(self, mesh):
        self.mesh = mesh
        self.t = ttnn.from_torch(torch.zeros(32, STATE_WORDS, dtype=torch.int32), dtype=ttnn.uint32,
                                 layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip

    @staticmethod
    def rows(tok, pos, ctx, seed, temp, top_k, top_p) -> torch.Tensor:
        """one row per user (lists / tensors of length B): tok = the input token of the next step, pos its position,
        ctx = the 2 tokens before it (EOS-initialised), seed 64 bit"""
        B = len(tok)
        s = torch.zeros(32, STATE_WORDS, dtype=torch.int64)
        for u in range(B):
            s[u, S_TOK], s[u, S_POS] = int(tok[u]), int(pos[u])
            s[u, S_CTX0], s[u, S_CTX1] = int(ctx[u][0]), int(ctx[u][1])
            sd = int(seed[u]) & ((1 << 64) - 1)
            s[u, S_SEED_LO], s[u, S_SEED_HI] = sd & 0xFFFFFFFF, sd >> 32
            s[u, S_TEMP], s[u, S_TOPK], s[u, S_TOPP] = f32_bits(temp[u]), int(top_k[u]), f32_bits(top_p[u])
        return s

    def set(self, rows: torch.Tensor):
        r = rows.to(torch.int64)
        r = torch.where(r >= 0x80000000, r - (1 << 32), r).to(torch.int32)
        h = ttnn.from_torch(r, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, self.t)

    def get(self, chip: int = 0) -> torch.Tensor:
        return ttnn.to_torch(ttnn.get_device_tensors(self.t)[chip]).to(torch.int64) & 0xFFFFFFFF


def embedding_tensor(mesh, embed: torch.Tensor):
    """embed_tokens [VOCAB, 2048] -> bf16 row-major DRAM, page = one row (4 KB), replicated"""
    return ttnn.from_torch(embed.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
class SplitOutMatvec(Matvec):
    """a Matvec whose OutL1 destinations each take their own tile range (kernels/stages/matvec.hpp mv_io: per
    destination (noc x, noc y, addr, n0, n1)): destination d gets tiles [ranges[d][0], ranges[d][1]) at its addr"""

    def __init__(self, *a, ranges=None, **kw):
        super().__init__(*a, **kw)
        self.dest_ranges = ranges

    def calls(self, b):
        cl = super().calls(b)
        nd = len(self.out.cores)
        for c in cl:
            if c.risc == "nc":
                inner = c.rt

                def rt(chip, core, inner=inner):
                    v = list(inner(chip, core))
                    base = len(v) - 5 * nd
                    for d, (n0, n1) in enumerate(self.dest_ranges):
                        v[base + 5 * d + 3], v[base + 5 * d + 4] = n0, n1
                    return v

                c.rt = rt
        return cl


class HeadMatvec(Matvec):
    """the LM head: a Matvec whose output mover is head_mv.hpp's hd_mv_io: tile n -> top-k core n % NT at slot
    n // NT, then that slot's ready flag (flags tensor, 16 B per slot), so the top-k scans while the LM head streams"""

    headers = ("stages/matvec.hpp", "stages/head_mv.hpp")

    def __init__(self, *a, flags=None, **kw):
        super().__init__(*a, **kw)
        self.flags = flags

    def tensors(self):
        return super().tensors() + [self.flags]

    def calls(self, b):
        cl = super().calls(b)
        cores = self.out.cores
        nd = len(cores)
        la, fa = self.out.addr.buffer_address(), self.flags.buffer_address()
        dargs = [v for c in cores for v in (*b.noc_xy(c), la, fa, 0)]
        for c in cl:
            if c.risc == "nc":
                assert c.fn == "mv_io"
                c.fn = "hd_mv_io"
                inner = c.rt

                def rt(chip, core, inner=inner):
                    v = list(inner(chip, core))
                    return v[: len(v) - 5 * nd] + dargs

                c.rt = rt
        return cl


class _TopkMerge(Stage):
    headers = ("stages/head.hpp",)

    def __init__(self, hd):
        self.hd, self.name = hd, "hd_topk"

    def tensors(self):
        return [self.hd.ldram] if self.hd.ldram is not None else []

    def calls(self, b):
        hd = self.hd
        mxy = [v for c in hd.merge for v in b.noc_xy(c)]
        rank = {c: i for i, c in enumerate(hd.tk)}
        mrank = {c: i for i, c in enumerate(hd.mcores)}
        lb, ib, cb = hd.lbuf.buffer_address(), hd.inbox.buffer_address(), hd.cbuf.buffer_address()
        px, py = b.noc_xy(hd.producer)

        fl = hd.flags.buffer_address()

        tl = hd.tl.buffer_address() if hd.tl is not None else 0

        ld = [hd.ldram.buffer_address()] if hd.ldram is not None else []  # at RT + 5 + 2 M

        def rt_t(chip, core):
            return [rank[core], lb, fl, ib, tl] + mxy + ld

        def rt_m(chip, core):
            return [mrank[core], ib, cb, px, py]

        tc = dict(B=b.batch, TR=b.tr, NT=hd.nt, NTILE=VCHIP // TILE, M=hd.m, LTB=b.tr * TILE * 4, IN_SEM=hd.in_sem,
                  SCR=hd.scr, NR=hd.nr, CB_TL=hd.cb_tl, TL_CB=int(hd.tl_cb),
                  LDRAM=int(hd.ldram is not None))  # fmt: skip
        ct = list(ttnn.TensorAccessorArgs(hd.ldram).get_compile_time_args()) if hd.ldram is not None else []
        mc = dict(B=b.batch, TR=b.tr, NT=hd.nt, M=hd.m, IN_SEM=hd.in_sem, C_SEM=hd.c_sem, SCR=hd.scr)
        roles = ["hd"] + (["gr"] if hd.topk_on_glue else [])
        ks = ("br", "nc") + (("tr",) if hd.nr == 5 else ())
        cl = [Call(r, k, "hd_topk", tc, rt=rt_t, ct=ct) for r in roles for k in ks]
        return cl + [Call(r, k, "hd_merge", mc, rt=rt_m) for r in hd.mroles for k in ("br", "nc")]


class _Sample(Stage):
    headers = ("stages/head.hpp",)

    def __init__(self, hd):
        self.hd, self.name = hd, "hd_sample"

    def tensors(self):
        return [t for t in (self.hd.state.t, self.hd.abuf, self.hd.tslot) if t is not None]

    def calls(self, b):
        hd = self.hd
        rank = {c: i for i, c in enumerate(hd.mcores)}
        rxy = [v for c in hd.stream.cores for v in b.noc_xy(c)]
        st = hd.state.t
        ab = int(hd.abuf_addr) if hd.abuf is None else hd.abuf.buffer_address()
        args = [ab, st.buffer_address(), hd.tslot.buffer_address()]

        def rt(chip, core):
            return [rank[core]] + args + rxy

        ct = list(ttnn.TensorAccessorArgs(st).get_compile_time_args())
        c = dict(B=b.batch, BROWS=hd.ar.geom.brows, M=hd.m, VCHIP=VCHIP, RES_SEM=hd.res_sem,
                 RES_TARGET=hd.ar.out.targets[hd.merge[0]], SCR=hd.scr, NG=hd.stream.lay.NG,
                 EMB_SEM=hd.emb_sem)  # fmt: skip
        return [Call(r, "nc", "hd_sample", c, rt=rt, ct=ct) for r in hd.mroles]


class _Embed(Stage):
    """next-step input on the r cores ("gr" role): token slot -> embedding columns of the core -> r (4 branches)"""

    headers = ("stages/head.hpp",)

    def __init__(self, hd):
        self.hd, self.name = hd, "hd_embed"

    def tensors(self):
        return [self.hd.emb, self.hd.tslot, self.hd.stream.r]

    def calls(self, b):
        hd = self.hd
        lay = hd.stream.lay
        rank = {c: i for i, c in enumerate(hd.stream.cores)}
        args = [hd.tslot.buffer_address(), hd.emb.buffer_address(), hd.stream.r.buffer_address()]

        def rt(chip, core):
            return [rank[core]] + args

        ct = list(ttnn.TensorAccessorArgs(hd.emb).get_compile_time_args())
        c = dict(B=b.batch, T=lay.T, RB=lay.RB, NQ=lay.NQ, EMB_PB=H * 2, EMB_SEM=hd.emb_sem, SCR=hd.scr)
        return [Call("gr", k, "hd_embed", c, rt=rt, ct=ct) for k in ("br", "nc")]


class Head:
    """handle of the head stages in one program (built by add_head)"""


def placement_weights() -> list:
    """W_c [512, 2048]: column j of chip c's candidate row -> output column 512 c + j"""
    out = []
    for c in range(NCHIP):
        w = torch.zeros(512, 2048)
        w[torch.arange(512), 512 * c + torch.arange(512)] = 1.0
        out.append(w)
    return out


def add_head(b, stream, mixer: GrWeights, lm_head: torch.Tensor, producer, cores, state: DecodeState, emb,
             *, wdtype: str = "bf8", m: int | None = None, gr_wdtype: str = "bf16",
             topk_on_glue: bool = True, ring_tiles: int | None = None, topk_riscs: int = 5) -> Head:  # fmt: skip
    """mixer -> LM head -> top-k -> exchange -> sample -> next input. cores: the "hd" cores (disjoint from the stream's
    glue cores, the producer and the all-reduce lanes); lm_head: HF [VOCAB, 2048]. topk_on_glue: the LM head output
    and the local top-k also go to the stream's glue cores ("gr" role, idle once the mixer's x is out): the top-k scan
    is bound by the DM RISCs' L1 loads, so it scales with the core count. ring_tiles: request a deeper LM-head weight
    ring (the builder's ("ring", wdtype) CB, shrunk to fit L1 at build): the readers prefetch LM-head weights while the
    mixer runs. topk_riscs: 2 (BRISC + NCRISC scan) or 5 (+ the three TRISC threads of the top-k cores, idle otherwise:
    users split 5 ways)"""
    hd = Head()
    hd.stream, hd.producer, hd.state, hd.emb = stream, tuple(producer), state, emb
    hd.cores = [tuple(c) for c in cores]
    hd.topk_on_glue = topk_on_glue
    hd.tk = ([tuple(c) for c in stream.cores] if topk_on_glue else []) + hd.cores  # top-k cores (rank order)
    hd.nt = len(hd.tk)
    # merge / sampler cores: the hd cores, then (topk_on_glue) the glue cores: M = min(B, 16) -> one user per core
    hd.mcores = hd.cores + ([tuple(c) for c in stream.cores] if topk_on_glue else [])
    hd.m = m or min(b.batch, len(hd.mcores), 16)
    hd.merge = hd.mcores[: hd.m]
    # hd_merge: a merge core's users j = 0, 1, .. alternate BRISC / NCRISC; each RISC with users +1 on HD_C
    hd.c_incs = sum(min(2, -(-(b.batch - m_) // hd.m)) for m_ in range(hd.m))
    hd.mroles = ["hd"] + (["gr"] if any(c in hd.merge for c in map(tuple, stream.cores)) else [])
    tr = b.tr
    hd.rd = add_gr_read(b, "mix", stream, mixer, wdtype=gr_wdtype)
    if ring_tiles:
        b.cb(("ring", wdtype), b.readers.cores, wdtype, ring_tiles)
    # LM head: chip c's vocab slice; output tile n -> top-k core n % NT, slot n // NT (+ its ready flag)
    nt_v = VCHIP // TILE
    hd.nslots = -(-nt_v // hd.nt)
    assert hd.nslots <= 128, f"top-k: {hd.nt} cores -> {hd.nslots} slots per core (<= 128, head.hpp scan)"
    b.role("hd", hd.cores)
    # the host reads the logits every step in host-sampling mode: out of the L1 arena below TR 32 (layer.arena_exempt;
    # a no-op without the arena); at TR 32 it stays in (the B 32 fit), host reads there go through the slow path
    from .layer import arena_exempt

    with arena_exempt(b, tr < 32):
        hd.lbuf = b.l1_sharded(hd.tk, [tr, hd.nslots * TILE], "fp32", tile_rows=tr)
    # QMK_HEAD_LOGITS_DRAM=1 (off by default): each top-k core's BRISC also copies its logit tiles (tile n = page n,
    # [TR, 32] fp32) to a DRAM tensor [TR, VCHIP] per chip after its scan, for the host-sampling readback (read_logits
    # one to_torch instead of the per-core L1 path; at TR 32 lbuf is an L1-arena slice). Cost: TR x 248 KB of DRAM
    # writes per chip per step, overlapped with the merge / exchange.
    hd.ldram = None
    if os.environ.get("QMK_HEAD_LOGITS_DRAM", "0") == "1":
        hd.ldram = ttnn.from_torch(torch.zeros(tr, VCHIP), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                   tile=ttnn.Tile([tr, TILE]), device=b.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(b.mesh))  # fmt: skip
    hd.flags = b.l1_sharded(hd.tk, [1, hd.nslots * 4], "u32")
    hd.nr = topk_riscs
    assert hd.nr in (2, 5)
    # TRISC heaps / lists / ready words: a static CB (program-local L1), not a lockstep L1 tensor (-24.6 KB of the
    # decode stack's global L1 floor)
    # QMK_HEAD_TL_CB=1 (off by default until validated on device); else an L1 tensor (the runtime arg tl)
    hd.tl_cb = hd.nr == 5 and os.environ.get("QMK_HEAD_TL_CB", "0") == "1"
    hd.tl = b.l1_sharded(hd.tk, [1, TL_BYTES // 4], "u32") if hd.nr == 5 and not hd.tl_cb else None
    hd.cb_tl = b.cb(("hd", "tl"), hd.tk, "u32", 1, page_bytes=TL_BYTES) if hd.tl_cb else 0
    hd.l_out = OutL1(list(hd.tk), hd.lbuf, "hd_l")
    ws = [lm_head[c * VCHIP : (c + 1) * VCHIP].float().T.contiguous() for c in range(NCHIP)]
    hd.lm = b.add(HeadMatvec("lm_head", ws, hd.rd.xfeed, wdtype=wdtype, out_dtype="fp32", out=hd.l_out,
                             flags=hd.flags))  # fmt: skip
    del ws
    hd.l_sem = b.sem("hd_l", hd.tk)
    hd.in_sem = b.sem("hd_in", hd.mcores)
    hd.res_sem = b.sem("hd_res", hd.mcores)
    hd.scr = b.cb(
        "hd_scr", list(dict.fromkeys(hd.tk + [tuple(c) for c in stream.cores])), "u32", 1, page_bytes=SCR_BYTES
    )
    nu = -(-b.batch // hd.m)
    hd.inbox = b.l1_sharded(hd.mcores, [1, nu * hd.nt * 2 * KC], "u32")
    hd.cbuf = b.l1_sharded([hd.producer], [tr, 512], "bf16", tile_rows=tr)
    hd.c_sem = b.sem("hd_c", [hd.producer])
    b.add(_TopkMerge(hd))
    xc = b.add(XFeed("hd_cand", hd.producer, 512, buf=hd.cbuf, in_key="hd_c",
                     in_target=b.sem_add("hd_c", hd.producer, hd.c_incs)))  # fmt: skip
    brows = b.batch if b.batch <= 16 else 32
    vbytes = 2048 if brows >= 32 else 64 * brows
    # QMK_HEAD_ABUF_XLAND=1 (default at TR >= 32: the B 32 stack's L1 arena; validated at B 1 / 8 / 32 both ways, h22; 0 / 1 forces): the all-reduce result
    # lands in the readers' x landing tensor's address range on the merge cores (lockstep L1: that range is reserved
    # on every core and only the reader rectangles use it) instead of its own 128 KB tensor. The host can't read it
    # then (read_candidates returns None).
    ev = os.environ.get("QMK_HEAD_ABUF_XLAND", "")
    hd.abuf_xland = ev == "1" if ev in ("0", "1") else tr >= 32
    if hd.abuf_xland:
        rect = {tuple(c) for c in b.rect_cores}
        assert not any(tuple(c) in rect for c in hd.mcores), "abuf in x_land's range: merge cores on a reader rect"
        hd.abuf = None
        hd.abuf_addr = _XLandAddr(b, 64 * vbytes)
    else:
        hd.abuf = b.l1_sharded(hd.mcores, [1, 64 * vbytes // 4], "u32")
        hd.abuf_addr = hd.abuf
    hd.ar = FabricAllReduceStage("hd_ar", ArOut(list(hd.merge), hd.abuf_addr, "hd_res"))
    hd.xchg = b.add(FarMatvec("hd_xchg", placement_weights(), xc, hd.ar, wdtype="bf8", fidelity="hifi4"))
    b.add(hd.ar)
    hd.tslot = b.l1_sharded(list(stream.cores), [1, 32 * 4], "u32")
    hd.emb_sem = b.sem("hd_emb", list(stream.cores))
    b.add(_Sample(hd))
    b.add(_Embed(hd))
    return hd


# ---------------------------------------------------------------------------------------------------------------------
# host readback helpers
def read_logits(hd, B: int, chip: int, l1: bool = False) -> torch.Tensor:
    """chip's logits slice [B, VCHIP]: from the DRAM copy (QMK_HEAD_LOGITS_DRAM) unless l1, else from the hd cores'
    L1 buffers"""
    if hd.ldram is not None and not l1:
        return ttnn.to_torch(ttnn.get_device_tensors(hd.ldram)[chip]).float()[:B]
    t = ttnn.to_torch(ttnn.get_device_tensors(hd.lbuf)[chip]).float()  # [nt * TR, wmax * 32] tile layout undone
    return untile_logits(t, hd.nt, B)


def untile_logits(t: torch.Tensor, nt: int, B: int) -> torch.Tensor:
    """[nt * rows, wmax * 32] (core r's rows, its tiles s side by side) -> [B, VCHIP]: logit tile n = core n % nt, slot
    n // nt. One permute (was a 1940-step Python loop per chip, ~6 ms each: host-sampled decode steps pay it)."""
    rows, w = t.shape[0] // nt, t.shape[1] // TILE
    v = t.reshape(nt, rows, w, TILE)[:, :B]  # [r, b, s, 32]
    return v.permute(1, 2, 0, 3).reshape(B, w * nt * TILE)[:, :VCHIP].contiguous()


class _XLandAddr:
    """int(): the readers' x landing tensor's address (allocated at build), checked to hold `need` bytes per core"""

    def __init__(self, b, need: int):
        self.b, self.need = b, need

    def __int__(self):
        t = self.b.state["x"]["land"]
        shard = t.memory_config().shard_spec.shape
        have = shard[0] * shard[1] * 2  # bf16
        assert have >= self.need, f"x_land shard {have} B < the all-reduce result {self.need} B"
        return t.buffer_address()


def read_candidates(hd, B: int, chip: int = 0):
    """decode the exchanged candidates on `chip`: keys [B, 4, 32] (int64), global ids [B, 4, 32]; None when the
    result lands in x_land's range (hd.abuf_xland: not readable from the host)"""
    if hd.abuf is None:
        return None
    w = ttnn.to_torch(ttnn.get_device_tensors(hd.abuf)[chip]).to(torch.int64) & 0xFFFFFFFF
    raw = w[0].to(torch.int32).contiguous()
    shard = raw.view(torch.int16).to(torch.int64) & 0xFFFF  # bf16 bits in the packed layout
    brows = hd.ar.geom.brows
    out = torch.zeros(B, 2048, dtype=torch.int64)
    for n in range(64):
        if brows <= 16:
            v = shard[n * 32 * brows : (n + 1) * 32 * brows].reshape(2, brows, 16)
            out[:, n * 32 : n * 32 + 16] = v[0, :B]
            out[:, n * 32 + 16 : n * 32 + 32] = v[1, :B]
        else:
            v = shard[n * 1024 : (n + 1) * 1024].reshape(4, 16, 16)
            full = torch.cat([torch.cat([v[0], v[1]], 1), torch.cat([v[2], v[3]], 1)], 0)
            out[:, n * 32 : n * 32 + 32] = full[:B]
    byte = bf16_to_byte(out)
    keys = torch.zeros(B, NCHIP, KC, dtype=torch.int64)
    ids = torch.zeros(B, NCHIP, KC, dtype=torch.int64)
    for c in range(NCHIP):
        e = byte[:, 512 * c : 512 * c + 6 * KC].reshape(B, KC, 6)
        keys[:, c] = e[..., 0] | (e[..., 1] << 8) | (e[..., 2] << 16) | (e[..., 3] << 24)
        ids[:, c] = c * VCHIP + (e[..., 4] | (e[..., 5] << 8))
    return keys, ids


def bf16_to_byte(b: torch.Tensor) -> torch.Tensor:
    f = (b.to(torch.int32) << 16).view(torch.float32)
    return f.round().to(torch.int64)


# ---------------------------------------------------------------------------------------------------------------------
# reference sampler (the same rule in float64, for tests)
def sample_probs(logits: torch.Tensor, temp: float, top_k: int, top_p: float) -> torch.Tensor:
    """distribution over the vocabulary of the device rule: top_k (<= 32) -> softmax(l / T) -> top_p prefix"""
    k = top_k if 0 < top_k <= KC else KC
    v, i = torch.topk(logits.double(), k)
    p = torch.softmax(v / temp, -1)
    before = torch.cumsum(p, -1) - p
    keep = before < top_p
    keep[0] = True
    p = torch.where(keep, p, torch.zeros_like(p))
    p = p / p.sum()
    out = torch.zeros(logits.shape[-1], dtype=torch.float64)
    out[i] = p
    return out
