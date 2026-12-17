# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 1: the Dflash2 draft on ONE chip of the TP-N design, stock ttnn ops, op for op the torch mirror ``mirror.py`` (the oracle).

    host tables (``RoundTables``, built from the anchors p and ADV with numpy)  ->  ``append`` (D5: taps -> fc -> hidden_norm -> K/V -> ring)
                                                                                 ->  ``block``  (D6: 5 layers over the 8 rows of each lane -> HID)
                                                                                 ->  ``scores`` (selector: lm_head shard, top-16, codebooks, edge scores)
    ``walk_host`` finishes the greedy walk on the host (phase 1; ``walk`` is the device version, same result).

Layouts (all activations 4-D ``[1, 1, rows, width]`` bf16 TILE, DRAM, 32 rows = 4 lanes x 8):
* block rows are LANE-MAJOR (row = lane * 8 + j); the taps of D5 arrive in the VERIFY layout (row = j * lanes + u): ``taps`` ``[5, 32, hidden]``.
* ring K / V per layer: ``[lanes, 1, RS, 128]`` (this rank's KV head). Writes are ``keep * ring + hit @ rows`` (``ring_write``): ``hit [lanes, 1, RS, 32]``
  one-hot over the 32 rows (lane + slot folded in by the host), ``keep [lanes, 1, RS, 1]``: exact in bf16, whole-ring traffic (the phase-1 stock
  path; the fused ``draft_ring`` op writes 8 rows per lane from a slot table).
* attention per lane: Q ``[lanes, 1, 4 heads x 8 rows, 128]``, scores ``[lanes, 1, 32, RS]`` (fp32), additive mask from ``ring.vis_mask`` (host table).
Numerics = the mirror with ``conv_exact`` + ``score_fp32``: matmul outputs that feed a conv / the softmax stay fp32, one rounding at the end.
NOT exercised off-chip: ``allreduce`` for tp > 1 (CCL), everything else runs on the single-chip simulator (``tests/draft_sim_check.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import PerRank, Single, cat
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import RankShard
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_walk import DraftWalk, out_words

BF16, FP32, TILE, RM, DRAM = (
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.TILE_LAYOUT,
    ttnn.ROW_MAJOR_LAYOUT,
    ttnn.DRAM_MEMORY_CONFIG,
)


@dataclass
class RoundTables:
    """Everything the host builds per round (numpy / torch, tiny except the three ring tables; plan 2.2 H0). ``ctx_*``: the D5 append of the verify rows
    (rows j * lanes + u at positions p_u + j); ``blk_*``: the draft block of anchors p' (rows u * 8 + j at positions p'_u + j).
    """

    ctx_cos: torch.Tensor  # [32, hd]
    ctx_sin: torch.Tensor
    ctx_hit: torch.Tensor  # [lanes, 1, RS, 32]
    ctx_keep: torch.Tensor  # [lanes, 1, RS, 1]
    blk_cos: torch.Tensor  # [32, hd]
    blk_sin: torch.Tensor
    blk_hit: torch.Tensor
    blk_keep: torch.Tensor
    mask: torch.Tensor  # [lanes, 1, 4 heads * 8, RS] additive
    p_ctx: tuple = ()  # [lanes] anchor positions of the D5 append / of the draft block: the device ring op builds its slots from them (``fused/draft_ring``)
    p_blk: tuple = ()


def _hit_keep(rows_lane, rows_slot, lanes, rs, dt=torch.bfloat16):
    hit = torch.zeros(lanes, 1, rs, len(rows_lane))
    for r, (u, s) in enumerate(zip(rows_lane, rows_slot)):
        hit[u, 0, s, r] = 1.0
    keep = 1.0 - hit.sum(-1, keepdim=True)
    return hit.to(dt), keep.to(dt)


def build_tables(
    cfg: DraftConfig,
    lanes: int,
    p_ctx,
    p_blk,
    q_heads: int,
    dt=torch.bfloat16,
    lo=None,
    lean: bool = False,
    rows: int = LANE_ROWS,
) -> RoundTables:
    """``rows`` = block rows per lane R (D-759: 8 = B 4, 4 = B 8, 2 = B 16; lanes * R = n <= 32). p_ctx [lanes]: anchor positions of the verify round whose taps are appended (D5); p_blk [lanes]: anchors p' of the draft block (p' = p + ADV); lo [lanes]: first position each lane's ring holds keys
    for (None = 0; a cold lane that started generating at P passes P, see ``ring.vis_mask``)."""
    rs, n = cfg.ring_slots, lanes * rows
    cpos = np.array([p_ctx[r % lanes] + r // lanes for r in range(n)])  # verify layout
    bpos = np.array([p_blk[r // rows] + r % rows for r in range(n)])  # lane-major
    cc, cs = R.rope_rows(cpos, cfg.hd, cfg.theta, dt)
    bc, bs = R.rope_rows(bpos, cfg.hd, cfg.theta, dt)
    if (
        lean
    ):  # D-749 R-T1: the ring path (``DraftFused(ring=True)``) computes its slots on the device and never reads the hit / keep tables (~0.5 ms of host numpy per round: 2 x [lanes, 1, RS, 32] fp32): None
        ch = ck = bh = bk = None
        mask = R.additive_mask_fast(list(p_blk), rows, rs, cfg.window, heads=q_heads, dtype=dt, lo=lo).unsqueeze(1)
    else:
        ch, ck = _hit_keep([r % lanes for r in range(n)], R.slot(cpos, rs), lanes, rs, dt)
        bh, bk = _hit_keep([r // rows for r in range(n)], R.slot(bpos, rs), lanes, rs, dt)
        mask = R.additive_mask(list(p_blk), rows, rs, cfg.window, heads=q_heads, dtype=dt, lo=lo).unsqueeze(1)
    return RoundTables(cc, cs, ch, ck, bc, bs, bh, bk, mask, tuple(int(x) for x in p_ctx), tuple(int(x) for x in p_blk))


class DraftTT:
    def __init__(
        self,
        dev,
        rank: RankShard,
        cfg: DraftConfig,
        *,
        lanes: int = 4,
        embed: torch.Tensor,
        lm_head_shard: torch.Tensor,
        allreduce=None,
        head_dtype=BF16,
        place=None,
        lane_rows: int = LANE_ROWS,
    ):
        """rank: ``weights.shard_weights`` output (torch, bf16); embed [vocab, hidden] bf16 (the target's table); lm_head_shard [vocab_per, hidden].
        ``place`` (``draft/place.py``): where the tensors live (default one device); with a ``Mesh`` / ``ViewRank`` placement ``rank`` is ``place.stack_ranks(...)`` and ``lm_head_shard`` a ``PerRank``.
        """
        self.place = place or Single(dev)
        shards = getattr(rank, "shards", None)
        s = shards[self.place.view] if shards and self.place.view is not None else rank.shard
        if s.kv_heads != 1:
            raise ValueError("DraftTT is the per-rank program of the TP design: exactly one KV head per rank")
        self.dev, self.cfg, self.s, self.lanes, self.rank = dev, cfg, s, lanes, rank
        self.R = lane_rows  # block rows per lane (D-759: 8 = B 4, 4 = B 8, 2 = B 16)
        self._mm_cache = {}
        self.mm_explicit = 0  # matmuls issued with an explicit program config (a test hook)
        self.n = lanes * self.R
        self.tiles = max(1, -(-self.n // 32))  # 32-row tiles of the block rows (D-796: 2 at B 8 x R 8 = 64)
        self.allreduce = allreduce or (lambda x: x)
        self.ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        h, hd, qd = cfg.hidden, cfg.hd, s.q_heads * cfg.hd
        self.qd = qd
        # ---- constants
        self.shift = self._t(_shift(self.n, self.R))
        self.expand = self._t(_expand(cfg))
        self.rot_q = self._t(_rot(hd, s.q_heads))
        self.rot_k = self._t(_rot(hd, 1))
        # ---- weights
        self.fc = self._t(rank.fc)
        self.g_hidden_norm, self.g_norm = self._gamma(rank.hidden_norm), self._gamma(rank.norm)
        self.sel_proj = self._t(rank.sel_proj)
        self.embed = (
            embed if isinstance(embed, ttnn.Tensor) else self.place.put(embed.to(torch.bfloat16).clone(), BF16, RM)
        )  # ranks of one chip share it
        self.head = self._t(lm_head_shard.t().contiguous(), head_dtype)  # [hidden, vocab_per]
        zero = torch.zeros(1, cfg.rank, dtype=torch.bfloat16)  # row vocab_per = zero row (ids of other ranks' shards)
        self.pred_cb = self.place.put(cat([rank.pred_cb, zero]), BF16, RM)
        self.succ_cb = self.place.put(cat([rank.succ_cb, zero]), BF16, RM)
        self._sel = {}
        self.L = []
        for ls in rank.layers:
            wq, wk, wv = ls.w_qkv[:, :qd], ls.w_qkv[:, qd : qd + hd], ls.w_qkv[:, qd + hd :]
            kp = lambda w: [
                self._t(w[:, i * cfg.ngroups : (i + 1) * cfg.ngroups]) for i in range(4)
            ]  # (pre tap0, pre tap1, post tap0, post tap1)
            self.L.append(
                dict(
                    in_ln=self._gamma(ls.in_ln),
                    post_ln=self._gamma(ls.post_ln),
                    q_norm=self._gamma(ls.q_norm),
                    k_norm=self._gamma(ls.k_norm),
                    wq=self._t(wq),
                    wk=self._t(wk),
                    wv=self._t(wv),
                    wo=self._t(ls.w_o),
                    wg=self._t(ls.w_gu[:, : s.inter_per]),
                    wu=self._t(ls.w_gu[:, s.inter_per :]),
                    wd=self._t(ls.w_down),
                    a_kp=kp(ls.a_kp),
                    m_kp=kp(ls.m_kp),
                    a_base=[[self._t(ls.a_base[w, k].reshape(1, h)) for k in range(2)] for w in range(2)],
                    m_base=[[self._t(ls.m_base[w, k].reshape(1, h)) for k in range(2)] for w in range(2)],
                )
            )
        # kv-only projections of D5: all layers' [k | v] of this rank's KV head in ONE matmul, split per layer at the output
        self.w_kv = [self._t(rank.w_kv_all[:, l * 2 * hd : (l + 1) * 2 * hd]) for l in range(cfg.layers)]
        # ---- rings (zeros)
        z = torch.zeros(lanes, 1, cfg.ring_slots, hd, dtype=torch.bfloat16)
        self.ringK = [self._t(z) for _ in range(cfg.layers)]
        self.ringV = [self._t(z) for _ in range(cfg.layers)]

    # ------------------------------------------------------------------------------------------------------------------------------- helpers
    def _prep(self, x, dtype=BF16):
        if dtype == BF16 and x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        while x.dim() < 4:
            x = x.unsqueeze(0)
        return x.contiguous()

    def _t(self, x, dtype=BF16):
        """torch (or ``PerRank``) -> TILE tensor on the device, leading dims padded to 4-D (a 3-D / 2-D tensor is the trailing dims of ``[1, 1, ., .]``)."""
        return self.place.put(self._prep(x, dtype), dtype, TILE)

    def _refill(self, dev_tensor, x, dtype=BF16):
        """``_t`` into an existing device tensor, in place (same address)."""
        self.place.refill(dev_tensor, self._prep(x, dtype), dtype, TILE)

    def _gamma(self, g):
        return ttnn.from_torch(
            g.to(torch.bfloat16).reshape(1, 1, -1, 32), dtype=BF16, layout=RM, device=self.dev, memory_config=DRAM
        )

    def up(self, x, dtype=BF16):
        return self._t(x, dtype)

    mm_tiles = 0  # weight-streaming matmuls: 0 = the stock auto config (in0_block_w 2); T > 0 = explicit 1D-mcast config with ~T weight tiles in flight per block (``_mm_cfg``)

    def _mm_cfg_for(self, a, b, tiles):
        """the explicit config at ``tiles`` weight tiles in flight (profiling window variants)"""
        old, self.mm_tiles = self.mm_tiles, tiles
        try:
            return self._mm_cfg(a, b)
        finally:
            self.mm_tiles = old

    def _mm_cfg(self, a, b):
        """G-E2 profile (ke_prof_1215_1453Z): every weight matmul [32, K] @ [K, N] takes 25-34 us whatever its size (wk 0.5 MB 25 us, wg 6.3 MB 34 us = 4 GB/s per core): the stock auto config
        streams in0_block_w = 2 tiles per barrier (matmul_program_config.cpp: ``K / 32 % 2 == 0 ? 2 : 1``), a latency chain. Here: one output tile column group per core (per_core_N = N tiles over
        the grid, 1 when N <= the grid), ``in0_block_w`` = the largest divisor of K tiles with ``in0_block_w * per_core_N <= mm_tiles`` (never below the stock 2), mcast_in0. None = stock (batched
        / non-weight operands, a tile row count other than 1)."""
        if not self.mm_tiles:
            return None
        sa, sb = tuple(a.shape), tuple(b.shape)
        if len(sa) < 2 or sa[-2] != 32 or any(d != 1 for d in sa[:-2]) or any(d != 1 for d in sb[:-2]):
            return None
        kt, nt = sb[-2] // 32, sb[-1] // 32
        key = (kt, nt, self.mm_tiles)
        if key not in self._mm_cache:
            g = self.dev.compute_with_storage_grid_size()
            p = max(1, -(-nt // (g.x * g.y)))  # per_core_N
            cores = -(-nt // p)
            gx = min(cores, g.x)
            gy = -(-cores // gx)
            bw = max(d for d in range(1, kt + 1) if kt % d == 0 and (d <= max(2, self.mm_tiles // p)))
            sw = max(d for d in range(1, 5) if p % d == 0)  # fp32 dest: <= 4 tiles per subblock
            self._mm_cache[key] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(gx, gy),
                in0_block_w=bw,
                out_subblock_h=1,
                out_subblock_w=sw,
                per_core_M=1,
                per_core_N=p,
                fuse_batch=True,
                fused_activation=None,
                mcast_in0=True,
            )
        return self._mm_cache[key]

    def mm(self, a, b, out=BF16):
        pc = self._mm_cfg(a, b)
        self.mm_explicit += pc is not None
        return ttnn.matmul(a, b, dtype=out, memory_config=DRAM, compute_kernel_config=self.ckc, program_config=pc)

    def rms(self, x, gamma):
        return ttnn.rms_norm(x, epsilon=self.cfg.eps, weight=gamma, memory_config=DRAM, compute_kernel_config=self.ckc)

    def to_bf16(self, x):
        return ttnn.typecast(x, BF16) if x.dtype != BF16 else x

    # ------------------------------------------------------------------------------------------------------------------------------ small blocks
    def head_norm(self, x, gamma, heads):
        """per-head RMSNorm of x [1,1,32,heads*hd]: view as [heads * 32 rows, hd] rows (a norm is per row of hd)."""
        if heads == 1:
            return self.rms(x, gamma)
        hd = self.cfg.hd
        r = ttnn.to_layout(x, RM)
        r = ttnn.reshape(r, (1, 1, self.n * heads, hd))
        r = ttnn.to_layout(r, TILE)
        r = self.rms(r, gamma)
        r = ttnn.to_layout(r, RM)
        r = ttnn.reshape(r, (1, 1, self.n, heads * hd))
        return ttnn.to_layout(r, TILE)

    def rope(self, x, cos, sin, rot):
        """x * cos + (x @ rot) * sin: rot is the +-1 half-swap matrix (exact); cos / sin [32, heads * hd] tiled by the caller."""
        a = ttnn.multiply(x, cos, memory_config=DRAM)
        b = ttnn.multiply(self.mm(x, rot), sin, memory_config=DRAM)
        return ttnn.add(a, b, memory_config=DRAM)

    def ring_write(self, ring, rows, hit, keep):
        """ring [lanes,1,RS,hd] <- keep * ring + hit @ rows (rows [1,1,32,hd]); in place."""
        placed = ttnn.matmul(hit, rows, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ckc)
        kept = ttnn.multiply(ring, keep, memory_config=DRAM)
        ttnn.add(kept, placed, output_tensor=ring)
        ttnn.deallocate(placed)
        ttnn.deallocate(kept)

    def ring_rows(self, l, k, v, T):
        """The ring write of layer l's K / V rows (the stock hit / keep chain; ``DraftFused`` overrides it with the one-program op): ``T`` = the block tables (dict) or the D5 tables (dict)."""
        self.ring_write(self.ringK[l], k, T["hit"], T["keep"])
        self.ring_write(self.ringV[l], v, T["hit"], T["keep"])

    def conv(self, x, kps, bases, which):
        """Dynamic grouped 2-tap conv (``mirror.conv``, conv_exact): x [1,1,32,h] bf16 -> (out bf16, [delta0, delta1] of the OTHER conv, fp32 [1,1,32,G])."""
        d = [self.mm(x, kp, FP32) for kp in kps]  # pre0, pre1, post0, post1 [1,1,32,G] fp32
        mine, other = (d[0:2], d[2:4]) if which == 0 else (d[2:4], d[0:2])
        return self._conv_core(x, mine, bases[which]), other

    def _conv_core(self, x, dk, base):
        ex = [self.mm(dk[k], self.expand, FP32) for k in range(2)]  # exact 0/1 expansion group -> channel
        c = [ttnn.add(ex[k], base[k], dtype=FP32, memory_config=DRAM) for k in range(2)]
        shifted = self.mm(self.shift, x, FP32)  # x[t - 1] inside each lane's 8 rows, 0 at the first
        t0 = ttnn.multiply(c[0], x, dtype=FP32, memory_config=DRAM)
        t1 = ttnn.multiply(c[1], shifted, dtype=FP32, memory_config=DRAM)
        out = ttnn.add(t0, t1, dtype=BF16, memory_config=DRAM)
        for t in ex + c + [shifted, t0, t1]:
            ttnn.deallocate(t)
        return out

    def attention(self, l, xs, T: dict):
        """xs [1,1,32,h] -> this rank's attention PARTIAL (o_proj of its heads; sum over ranks = the output); block K/V written in place into the ring before the scores."""
        cfg, s, W = self.cfg, self.s, self.L[l]
        hd, qh, B = cfg.hd, s.q_heads, self.lanes
        q = self.head_norm(self.mm(xs, W["wq"]), W["q_norm"], qh)
        k = self.rms(self.mm(xs, W["wk"]), W["k_norm"])
        v = self.mm(xs, W["wv"])
        q = self.rope(q, T["cosq"], T["sinq"], self.rot_q)
        k = self.rope(k, T["cosk"], T["sink"], self.rot_k)
        self.ring_rows(l, k, v, T)
        # Q [32 lane-major rows, qh*hd] -> [lanes, 1, qh * 8 (head, row), hd]
        q4 = ttnn.to_layout(q, RM)
        q4 = ttnn.reshape(q4, (B, self.R, qh, hd))
        q4 = ttnn.permute(q4, (0, 2, 1, 3))
        q4 = ttnn.reshape(q4, (B, 1, qh * self.R, hd))
        q4 = ttnn.to_layout(q4, TILE)
        kt = ttnn.transpose(self.ringK[l], -2, -1)  # [lanes, 1, hd, RS]
        sc = ttnn.matmul(q4, kt, dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ckc)
        sc = ttnn.multiply(sc, hd**-0.5, dtype=FP32, memory_config=DRAM)
        sc = ttnn.add(sc, T["mask"], dtype=FP32, memory_config=DRAM)
        pr = ttnn.softmax(sc, dim=-1, numeric_stable=True)
        pr = self.to_bf16(pr)
        o = ttnn.matmul(
            pr, self.ringV[l], dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ckc
        )  # [lanes, 1, qh * 8, hd]
        o = ttnn.to_layout(o, RM)
        o = ttnn.reshape(o, (B, qh, self.R, hd))
        o = ttnn.permute(o, (0, 2, 1, 3))
        o = ttnn.reshape(o, (1, 1, self.n, qh * hd))
        o = ttnn.to_layout(o, TILE)
        out = self.mm(o, W["wo"])  # this rank's PARTIAL sum: the caller all-reduces
        for t in (q, k, v, q4, kt, sc, pr):
            ttnn.deallocate(t)
        return out

    def mlp(self, l, xs):
        W = self.L[l]
        g = ttnn.silu(self.mm(xs, W["wg"]), memory_config=DRAM)
        act = ttnn.multiply(g, self.mm(xs, W["wu"]), memory_config=DRAM)
        return self.mm(act, W["wd"])  # this rank's PARTIAL sum

    # ------------------------------------------------------------------------------------------------------------------------------------ D5
    def ctx_kv_rows(self, taps):
        """taps ttnn [1,1,32,5*hidden] (tap-major concat, VERIFY layout) -> CTXH [1,1,32,hidden]."""
        return self.rms(self.mm(taps, self.fc), self.g_hidden_norm)

    def append(self, taps_cat, T: RoundTables, dev_tables=None):
        """D5: write all 8 verify rows of every lane at slots (p + j) mod RS (the host advances DLEN by ADV)."""
        d = dev_tables or self.upload_ctx(T)
        ctxh = self.ctx_kv_rows(taps_cat)
        hd = self.cfg.hd
        for l in range(self.cfg.layers):
            kv = self.mm(ctxh, self.w_kv[l])  # [1,1,32,2*hd]
            kv = ttnn.to_layout(kv, RM)
            k = ttnn.to_layout(ttnn.slice(kv, (0, 0, 0, 0), (1, 1, self.n, hd)), TILE)
            v = ttnn.to_layout(ttnn.slice(kv, (0, 0, 0, hd), (1, 1, self.n, 2 * hd)), TILE)
            k = self.rope(self.rms(k, self.L[l]["k_norm"]), d["cos"], d["sin"], self.rot_k)
            self.ring_rows(l, k, v, d)
            for t in (kv, k, v):
                ttnn.deallocate(t)
        ttnn.deallocate(ctxh)

    def load_ring(self, hr: "R.HostRing"):
        """Bulk-load the context window from a host ring (``mirror.fill`` / a prefill hook computed it; a LIST of one per device for the SPMD rank): K, V [layers, lanes, RS, 1, hd] -> the device rings. The chip-side bulk
        write of the same thing (prefill tap hook, plan 2.4) is phase 2; D5 appends stay on the device path."""
        hrs = (
            list(hr) if isinstance(hr, (list, tuple)) else None
        )  # the SPMD rank of a mesh: one host ring per device (PerRank upload)
        mk = lambda name, l: (  # noqa: E731
            PerRank([getattr(h, name)[l].permute(0, 2, 1, 3).contiguous() for h in hrs])
            if hrs
            else getattr(hr, name)[l].permute(0, 2, 1, 3).contiguous()
        )
        for l in range(self.cfg.layers):
            for ring, name in ((self.ringK, "K"), (self.ringV, "V")):
                x = mk(name, l)
                # IN PLACE when the ring tensor exists (the ctor allocates it): a captured trace keeps the ring's ADDRESS, so a second load (the next lane group of G-E4) must not move it (G-E4 traced 17:31Z: a rebound ring left
                # the traces on the freed old buffers: group 1 proposals_equal 0.00). A new tensor only for a ring of another shape.
                if tuple(ring[l].shape) == tuple(self._prep(x).shape):
                    self._refill(ring[l], x)
                else:
                    ring[l] = self._t(x)

    def upload_ctx(self, T):
        return dict(cos=self.up(T.ctx_cos), sin=self.up(T.ctx_sin), hit=self.up(T.ctx_hit), keep=self.up(T.ctx_keep))

    # ------------------------------------------------------------------------------------------------------------------------------------ D6
    def block(self, ids, T: RoundTables):
        """ids: torch long [32] lane-major block ids (anchor, MASK x7 per lane). -> HID [1,1,32,hidden] bf16. Drives ``block_steps`` with this rank's ``allreduce``."""
        g = self.block_steps(ids, T)
        try:
            part = next(g)
            while True:
                part = g.send(self.allreduce(part))
        except StopIteration as e:
            return e.value

    def block_steps(self, ids, T: RoundTables):
        """The draft block as a generator: it YIELDS each partial sum that needs an all-reduce (2 per layer: o_proj, down_proj) and expects the reduced tensor to be sent
        back. A mesh run sends ``ttnn.all_reduce(partial)``; ``run_lockstep`` interleaves the tp ranks of one chip and sums their partials (G-E1 on a single chip).
        """
        cfg, s, qh = self.cfg, self.s, self.s.q_heads
        tab = dict(
            cosk=self.up(T.blk_cos),
            sink=self.up(T.blk_sin),
            cosq=self.up(T.blk_cos.repeat(1, qh)),
            sinq=self.up(T.blk_sin.repeat(1, qh)),
            hit=self.up(T.blk_hit),
            keep=self.up(T.blk_keep),
            mask=self.up(T.mask),
        )
        idt = ttnn.from_torch(
            ids.to(torch.int32).reshape(1, self.n), dtype=ttnn.uint32, layout=RM, device=self.dev, memory_config=DRAM
        )
        res = ttnn.embedding(idt, self.embed, layout=TILE, dtype=BF16)
        res = ttnn.reshape(res, (1, 1, self.n, cfg.hidden))
        h = None
        for l in range(cfg.layers):
            W = self.L[l]
            if h is None:
                a = self.rms(res, W["in_ln"])
            else:
                res = ttnn.add(h, res, memory_config=DRAM)
                a = self.rms(res, W["in_ln"])
            a, d1 = self.conv(a, W["a_kp"], W["a_base"], 0)
            att = yield self.attention(l, a, tab)
            o = self._conv_core(att, d1, W["a_base"][1])
            res = ttnn.add(o, res, memory_config=DRAM)
            a = self.rms(res, W["post_ln"])
            a, d1 = self.conv(a, W["m_kp"], W["m_base"], 0)
            mlp = yield self.mlp(l, a)
            h = self._conv_core(mlp, d1, W["m_base"][1])
        res = ttnn.add(h, res, memory_config=DRAM)
        return self.rms(res, self.g_norm)

    # -------------------------------------------------------------------------------------------------------------------------------- selector
    def scores(self, hid, anchors, k):
        """hid [1,1,32,hidden]; the K proposal rows (j = 1..K) of every lane -> (cand ids [B*K, topk] int, scores [B*K, topk(pred), topk(cand)] fp32) as torch.
        TP rank 0 only for tp = 1 (a mesh version merges the per-rank top-16 and masks the codebook ids per shard)."""
        cfg, B = self.cfg, self.lanes
        sel = torch.zeros(B * k, self.n)
        for u in range(B):
            for j in range(k):
                sel[u * k + j, u * self.R + 1 + j] = 1.0
        rows = ttnn.matmul(
            self.up(sel), hid, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ckc
        )  # [1,1,B*K,hidden]
        logits = self.mm(rows, self.head)  # [1,1,B*K,vocab_per]
        vals, idx = ttnn.topk(logits, k=cfg.topk, dim=-1, largest=True, sorted=True)
        cand = self.place.read(idx).reshape(B * k, cfg.topk).to(torch.long)
        val = self.place.read(vals).reshape(B * k, cfg.topk).float()
        hp = self.place.read(self.mm(rows, self.sel_proj)).reshape(B * k, cfg.rank)
        pred = torch.cat(
            [
                torch.as_tensor(anchors).repeat_interleave(cfg.topk).view(B, 1, cfg.topk),
                cand.view(B, k, cfg.topk)[:, :-1],
            ],
            1,
        ).reshape(B * k, cfg.topk)
        pc = self._gather(self.pred_cb, pred)
        sc = self._gather(self.succ_cb, cand)
        ctx = ttnn.multiply(pc, self.up(hp.reshape(1, B * k, 1, cfg.rank)), memory_config=DRAM)
        trans = ttnn.matmul(
            ctx, ttnn.transpose(sc, -2, -1), dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ckc
        )
        trans = self.place.read(trans).reshape(B * k, cfg.topk, cfg.topk).float()
        return cand, val * cfg.mult, trans

    def prep_k(self, k):
        """The persistent selection matrix of a compiled K (a traced round must not allocate: call before any capture)."""
        B = self.lanes
        if k not in self._sel:
            sel = torch.zeros(B * k, self.n)
            for u in range(B):
                for j in range(k):
                    sel[u * k + j, u * self.R + 1 + j] = 1.0
            self._sel[k] = self.up(sel)
        return self._sel[k]

    def select_rows(self, hid, k, out=None):
        """The K proposal rows (j = 1..k) of every lane out of HID [1,1,32,hidden] -> [1,1,B*k,hidden] (a 0/1 selection matmul: exact); ``out``: a persistent tensor to write them into."""
        kw = {} if out is None else dict(optional_output_tensor=out)
        return ttnn.matmul(self.prep_k(k), hid, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ckc, **kw)

    def propose_device(self, hid, anchors, k, read=True):
        """The whole selector as ONE batched pass + ONE single-core walk op (no host step): hid [1,1,32,hidden] -> proposals torch [B, k].

        batched stage (all B * k proposal slots at once): sel matmul -> lm_head shard -> top-16 -> candidate ids -> predecessor ids (previous slot's candidates, the anchor for
        slot 0) -> 2 codebook gathers -> low-rank edge matmul E = unary + (A[pred] * proj(h)) . B[cand] for every (slot, pred, cand) at once -> ``draft_walk`` (the 7 dependent
        argmax lookups, one core). tp = 1 here; ``lockstep.selector_lockstep`` is the tp-rank version (per-rank top-16 merged on the host in phase 1).
        """
        cfg = self.cfg
        rows = self.select_rows(hid, k)
        vals, idx = ttnn.topk(self.mm(rows, self.head), k=cfg.topk, dim=-1, largest=True, sorted=True)  # [1,1,rows,16]
        cand = ttnn.reshape(ttnn.to_layout(ttnn.typecast(idx, ttnn.uint32), RM), (self.lanes * k, cfg.topk))
        return self.finish_proposals(rows, vals, cand, anchors, k, read=read)

    def _anchors(self, anchors):
        """[B, 1, topk] uint32 RM anchor ids (the predecessor of proposal slot 0): a fresh tensor here, a persistent one in ``DraftFused``."""
        B, topk = self.lanes, self.cfg.topk
        return ttnn.from_torch(
            torch.as_tensor(anchors).to(torch.int32).reshape(B, 1, 1).expand(B, 1, topk).contiguous(),
            dtype=ttnn.uint32,
            layout=RM,
            device=self.dev,
            memory_config=DRAM,
        )

    def _walk_out(self):
        return ttnn.from_torch(
            torch.zeros(1, 1, 1, out_words(self.lanes, self.R - 1), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=RM,
            device=self.dev,
            memory_config=DRAM,
        )

    def finish_proposals(self, rows, vals, cand, anchors, k, pc_sc=None, read=True, out=None):
        """From the top-16 (vals bf16 [1,1,B*k,16], cand uint32 RM [B*k,16]) to the proposals: pred ids, codebook gathers (``pc_sc`` = (pc, sc) when the tp ranks gathered them),
        edge matmul, bf16 round, unary add, the walk op."""
        cfg, B = self.cfg, self.lanes
        rows_n = B * k
        if pc_sc is None:  # (the tp callers gathered already: no pred ids to build)
            c3 = ttnn.reshape(cand, (B, k, cfg.topk))
            anc = self._anchors(anchors)
            pred = anc if k == 1 else ttnn.concat([anc, ttnn.slice(c3, (0, 0, 0), (B, k - 1, cfg.topk))], dim=1)
            pred = ttnn.reshape(pred, (rows_n, cfg.topk))
            pc, sc = self._gather(self.pred_cb, pred), self._gather(self.succ_cb, cand)
        else:
            pc, sc = pc_sc  # [1,rows,16,rank] each
        hp = ttnn.to_layout(
            ttnn.reshape(ttnn.to_layout(self.mm(rows, self.sel_proj), RM), (1, rows_n, 1, cfg.rank)), TILE
        )
        ctx = ttnn.multiply(pc, hp, memory_config=DRAM)  # bf16, like the reference's bf16 product
        trans = ttnn.matmul(
            ctx, ttnn.transpose(sc, -2, -1), dtype=FP32, memory_config=DRAM, compute_kernel_config=self.ckc
        )  # [1,rows,16,16]
        trans = ttnn.typecast(ttnn.typecast(trans, BF16), FP32)  # the reference rounds the edge term to bf16
        unary = ttnn.typecast(vals, FP32)
        unary = ttnn.to_layout(ttnn.reshape(ttnn.to_layout(unary, RM), (1, rows_n, 1, cfg.topk)), TILE)
        if cfg.mult != 1.0:
            unary = ttnn.multiply(unary, cfg.mult, dtype=FP32, memory_config=DRAM)
        edges = ttnn.to_layout(ttnn.add(trans, unary, dtype=FP32, memory_config=DRAM), RM)
        out = (
            self._walk_out() if out is None else out
        )  # ``out``: a persistent words buffer (a traced stage must not allocate a tensor that outlives its capture)
        DraftWalk(
            self.dev, B, k, edges, cand, out
        ).run()  # rebuilt per call (the buffers are the call's); ``read=False`` returns the DEVICE words [1, 1, 1, 32] uint32 (word j B + u = proposal j + 1 of lane u)
        if not read:
            return out
        words = self.place.read(out).reshape(-1).to(torch.int64) & 0xFFFFFFFF
        return words[: k * B].reshape(k, B).t().contiguous()

    def _gather(self, table, ids):
        """codebook rows for ids [rows, topk] -> [rows, topk, rank] bf16 TILE on device (ids of this shard only; tp = 1: all)."""
        rows, tk = ids.shape
        it = (
            ids
            if isinstance(ids, ttnn.Tensor)
            else ttnn.from_torch(
                ids.to(torch.int32).reshape(rows, tk), dtype=ttnn.uint32, layout=RM, device=self.dev, memory_config=DRAM
            )
        )
        out = ttnn.embedding(it, table, layout=TILE, dtype=BF16)
        return ttnn.reshape(out, (1, rows, tk, self.cfg.rank))

    @staticmethod
    def walk_host(cand, unary, trans, B, k):
        scores = unary[:, None, :] + trans  # [B*K, pred, cand]
        out = torch.zeros(B, k, dtype=torch.long)
        for u in range(B):
            i = int(scores[u * k, 0].argmax())
            out[u, 0] = cand[u * k, i]
            for j in range(1, k):
                i = int(scores[u * k + j, i].argmax())
                out[u, j] = cand[u * k + j, i]
        return out


# ------------------------------------------------------------------------------------------------------------------------------------ constants
def _shift(n, rows):
    s = torch.zeros(n, n)
    for t in range(n):
        if t % rows:
            s[t, t - 1] = 1.0
    return s


def _expand(cfg: DraftConfig):
    e = torch.zeros(cfg.ngroups, cfg.hidden)
    for g in range(cfg.ngroups):
        e[g, g * cfg.conv_gs : (g + 1) * cfg.conv_gs] = 1.0
    return e


def _rot(hd, heads):
    """x @ rot = rotate_half(x) per head: out[:hd/2] = -x[hd/2:], out[hd/2:] = x[:hd/2]."""
    r = torch.zeros(hd, hd)
    h2 = hd // 2
    for i in range(h2):
        r[h2 + i, i] = -1.0  # out[i] = -x[h2 + i]
        r[i, h2 + i] = 1.0  # out[h2 + i] = x[i]
    return torch.block_diag(*[r] * heads)
