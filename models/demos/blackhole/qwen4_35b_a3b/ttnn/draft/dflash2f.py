# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 2: ``DraftFused`` = ``DraftTT`` with the fused ops (``fused/dyn_conv``, ``fused/draft_ring``, ...) replacing the stock chains, switchable one by one (``FusedOpts``) so each
step is validated against the stock program (the phase 1 program, itself validated against the torch mirror and G-E1 on silicon). The stock ``DraftTT`` stays the oracle of the device
algebra; ``mirror.DraftMirror`` the oracle of the math.

D5 of all layers: 62 -> 10 programs. Programs per layer of the D6 block, stock -> fused (measured counts: ``tools/draft_op_count.py``): conv 40 -> 6 (one kernel_projection matmul + pre + post apply per sublayer), ring write 6 -> 1."""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import BF16, DRAM, FP32, RM, DraftTT, RoundTables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_ring import POS_WORDS, DraftRingWrite
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.dyn_conv import DynConv


@dataclass
class FusedOpts:
    conv: bool = True  # fused/dyn_conv (+ one kernel_projection matmul per sublayer)
    ring: bool = True  # fused/draft_ring write (device slot arithmetic, no hit / keep tables)
    d5: bool = True  # D5 context append of all layers at once: batched kv matmuls, ONE norm / rope chain, ONE ring program (needs ring)


class DraftFused(DraftTT):
    def __init__(self, *a, opts: FusedOpts | None = None, **kw):
        super().__init__(*a, **kw)
        self.o = opts or FusedOpts()
        cfg, h = self.cfg, self.cfg.hidden
        if self.o.d5 and not self.o.ring:
            raise ValueError("FusedOpts.d5 needs ring")
        self.pos_ctx = self._pos_tensor()
        self.pos_blk = self._pos_tensor()
        if self.o.d5:
            hd, L = cfg.hd, cfg.layers
            w = self.rank.w_kv_all.reshape(cfg.hidden, L, 2, hd)  # columns (layer, k | v, hd)
            self.D5 = dict(
                wk=self._t(w[:, :, 0].permute(1, 0, 2).unsqueeze(1).contiguous()),  # [L, 1, hidden, hd]: batch = layer
                wv=self._t(w[:, :, 1].permute(1, 0, 2).unsqueeze(1).contiguous()),
                gk=self._t(torch.stack([ls.k_norm for ls in self.rank.layers]).reshape(L, 1, 1, hd)),
            )
        self.F = []
        for ls in self.rank.layers:
            base = lambda b: ttnn.from_torch(
                b.reshape(1, 1, 4, h).to(torch.bfloat16), dtype=BF16, layout=RM, device=self.dev, memory_config=DRAM
            )  # rows (pre tap0, pre tap1, post tap0, post tap1)
            self.F.append(
                dict(
                    a_kp=self._t(ls.a_kp),
                    m_kp=self._t(ls.m_kp),
                    a_conv=DynConv(self.dev, h, cfg.conv_gs, base(ls.a_base)),
                    m_conv=DynConv(self.dev, h, cfg.conv_gs, base(ls.m_base)),
                )
            )

    # ------------------------------------------------------------------------------------------------------------------------ device position tables
    def _pos_tensor(self):
        return ttnn.from_torch(
            torch.zeros(1, 1, 1, POS_WORDS, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=RM,
            device=self.dev,
            memory_config=DRAM,
        )

    def set_pos(self, dev_tensor, p):
        """Rewrite a persistent position table in place (a host write before a trace replay): word u = p_u."""
        words = torch.zeros(POS_WORDS, dtype=torch.int32)
        words[: len(p)] = torch.as_tensor([int(x) for x in p], dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(words.reshape(1, 1, 1, POS_WORDS), dtype=ttnn.uint32, layout=RM), dev_tensor
        )

    # ------------------------------------------------------------------------------------------------------------------------ D5
    def upload_ctx(self, T: RoundTables):
        if not self.o.ring:
            return super().upload_ctx(T)
        self.set_pos(self.pos_ctx, T.p_ctx)
        return dict(cos=self.up(T.ctx_cos), sin=self.up(T.ctx_sin), kind="ctx")

    def ring_rows(self, l, k, v, T):
        if not self.o.ring:
            return super().ring_rows(l, k, v, T)
        ctx = T.get("kind") == "ctx"
        DraftRingWrite(
            self.dev,
            self.lanes,
            self.cfg.ring_slots,
            self.cfg.hd,
            self.ringK[l],
            self.ringV[l],
            self.pos_ctx if ctx else self.pos_blk,
            row_layout=1 if ctx else 0,
        ).write(k, v)

    def append(self, taps_cat, T: RoundTables, dev_tables=None):
        """D5 for ALL layers in 10 programs: fc, hidden_norm, K and V matmuls batched over the layers (in0 broadcast), one norm + gamma, rope (rot matmul, x * cos, addcmul), ONE ring write."""
        if not self.o.d5:
            return super().append(taps_cat, T, dev_tables)
        d = dev_tables or self.upload_ctx(T)
        cfg = self.cfg
        ctxh = self.ctx_kv_rows(taps_cat)
        k5, v5 = self.mm(ctxh, self.D5["wk"]), self.mm(ctxh, self.D5["wv"])  # [L, 1, 32, hd]
        kn = ttnn.rms_norm(k5, epsilon=cfg.eps, memory_config=DRAM, compute_kernel_config=self.ckc)
        kn = ttnn.multiply(kn, self.D5["gk"], memory_config=DRAM)  # per-layer gamma (rows broadcast)
        k = ttnn.addcmul(
            ttnn.multiply(kn, d["cos"], memory_config=DRAM),
            self.mm(kn, self.rot_k),
            d["sin"],
            value=1.0,
            memory_config=DRAM,
        )  # x cos + (x rot) sin
        DraftRingWrite(
            self.dev, self.lanes, cfg.ring_slots, cfg.hd, self.ringK, self.ringV, self.pos_ctx, row_layout=1
        ).write(k, v5)
        for t in (ctxh, k5, v5, kn, k):
            ttnn.deallocate(t)

    # ------------------------------------------------------------------------------------------------------------------------ D6
    def block_steps(self, ids, T: RoundTables):
        cfg, qh = self.cfg, self.s.q_heads
        tab = dict(
            cosk=self.up(T.blk_cos),
            sink=self.up(T.blk_sin),
            cosq=self.up(T.blk_cos.repeat(1, qh)),
            sinq=self.up(T.blk_sin.repeat(1, qh)),
            mask=self.up(T.mask),
            kind="blk",
        )
        if self.o.ring:
            self.set_pos(self.pos_blk, T.p_blk)
        else:
            tab.update(hit=self.up(T.blk_hit), keep=self.up(T.blk_keep))
        idt = ttnn.from_torch(
            ids.to(torch.int32).reshape(1, self.n), dtype=ttnn.uint32, layout=RM, device=self.dev, memory_config=DRAM
        )
        res = ttnn.reshape(
            ttnn.embedding(idt, self.embed, layout=ttnn.TILE_LAYOUT, dtype=BF16), (1, 1, self.n, cfg.hidden)
        )
        h = None
        for l in range(cfg.layers):
            W, F = self.L[l], self.F[l]
            if h is not None:
                res = ttnn.add(h, res, memory_config=DRAM)
            a = self.rms(res, W["in_ln"])
            a, d_post = self._conv_pre(a, W["a_kp"], W["a_base"], F["a_kp"], F["a_conv"])
            att = yield self.attention(l, a, tab)
            o = self._conv_post(att, d_post, W["a_base"][1], F["a_conv"])
            res = ttnn.add(o, res, memory_config=DRAM)
            a = self.rms(res, W["post_ln"])
            a, d_post = self._conv_pre(a, W["m_kp"], W["m_base"], F["m_kp"], F["m_conv"])
            mlp = yield self.mlp(l, a)
            h = self._conv_post(mlp, d_post, W["m_base"][1], F["m_conv"])
        res = ttnn.add(h, res, memory_config=DRAM)
        return self.rms(res, self.g_norm)

    def _conv_pre(self, x, kps, bases, kp_all, conv_op):
        """-> (conv_pre(x), state for conv_post): the fused path's state is the [32, 4G] fp32 kernel_projection output; the stock path's the other conv's deltas."""
        if not self.o.conv:
            return self.conv(x, kps, bases, 0)
        D = self.mm(x, kp_all, FP32)
        return conv_op.apply(x, D, 0), D

    def _conv_post(self, y, state, base_post, conv_op):
        if not self.o.conv:
            return self._conv_core(y, state, base_post)
        return conv_op.apply(y, state, 1)
