# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: torch MIRROR of the device decomposition of the Dflash2 draft (DFLASH2_PLAN.md 2.2 D5 / D6). No ttnn import, runs on CPU.

It computes what ``dflash2.py`` computes, op for op, in the SAME layout and with the same rounding points (``dt`` after every device op, fp32 inside
norms / softmax / silu like the stock kernels), so that

    g0/eval_al.Draft (the CPU reference)  <->  DraftMirror (the device algebra)  <->  dflash2.DraftTT (ttnn, same op list)

can be checked in two steps: the first arrow on the host in fp32 (proposals must be EXACTLY equal: every restructuring is exact algebra) and in bf16
(PCC / agreement), the second arrow on the simulator / chip. What is restructured relative to ``eval_al`` (and therefore proven here):

* TP ``tp`` ranks (``config.Shard``): column-sharded qkv / gate-up, row-sharded o / down with an all-reduce (``allreduce``), one KV head per rank;
* block rows are LANE-MAJOR (row = lane * 8 + j) so a lane's attention is a reshape and the in-block conv shift is "previous row of the same 8";
* the dynamic grouped conv = 1 matmul (kernel_projection) + 2 exact 0/1 matmuls (group -> channel expansion) + 1 shift matmul + 3 element-wise ops;
* attention over the RING only (``ring.vis_mask``): the block's own K/V are written in place at slots (p + i) mod RS before the layer's attention;
* the context append (D5) writes W = 8 rows per lane at lane-specific slots and advances by ADV; rows >= ADV may be garbage (tested);
* the 16-candidate selector over a VOCAB-SHARDED lm_head: local top-16 per rank -> merge (value desc, id asc) -> codebook rows gathered by masked
  per-shard lookup + sum (``gather_rows``: exact, one non-zero term per row);
* residual add + RMSNorm as 2 ops (add, rms_norm of the ROUNDED sum): the stock ``rms_norm`` does not return the sum, SGLang's fused kernel norms the
  unrounded sum; the only numerics difference to the reference (zero in fp32).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import shard_weights


# ------------------------------------------------------------------------------------------------------------ small device-op models
def rmsnorm(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def rope_apply(x, cos, sin):
    """neox rotary on x [rows, heads, hd] with cos / sin [rows, hd] (dt tables): x * cos + rotate_half(x) * sin, fp32 inside."""
    d = x.shape[-1]
    xf = x.float()
    rot = torch.cat([-xf[..., d // 2 :], xf[..., : d // 2]], -1)
    return (xf * cos.float()[:, None] + rot * sin.float()[:, None]).to(x.dtype)


def shift_matrix(lanes: int, rows: int, dt):
    """[lanes*rows, lanes*rows]: (S x)[t] = x[t - 1] inside a lane's block, 0 at the block's first row (conv tap 1)."""
    n = lanes * rows
    s = torch.zeros(n, n)
    for t in range(n):
        if t % rows:
            s[t, t - 1] = 1.0
    return s.to(dt)


def expand_matrix(cfg: DraftConfig, dt):
    """[ngroups, hidden] 0/1: channel c takes the coefficient of group c // conv_gs (exact in bf16: one non-zero product per output)."""
    e = torch.zeros(cfg.ngroups, cfg.hidden)
    for g in range(cfg.ngroups):
        e[g, g * cfg.conv_gs : (g + 1) * cfg.conv_gs] = 1.0
    return e.to(dt)


def add_norm(h, res, w, eps, exact):
    """(new residual, norm input -> normed): 2 stock ops round the sum first; the fused SGLang kernel norms the unrounded sum (``exact``)."""
    s = h.float() + res.float()
    r = s.to(h.dtype)
    return r, rmsnorm(s if exact else r, w, eps).to(h.dtype)


def mm(a, b):
    """bf16 / fp32 matmul with fp32 accumulation, result in a.dtype (what ttnn.matmul with fp32_dest_acc does)."""
    return (a.float() @ b.float()).to(a.dtype)


def allreduce(parts, mode="seq"):
    """tp partial sums -> sum. ``seq``: sequential adds each rounded to dt (a ring reduce rounds at every hop: the pessimistic model); ``fp32``: one rounding."""
    if mode == "fp32":
        return sum(p.float() for p in parts).to(parts[0].dtype)
    out = parts[0]
    for p in parts[1:]:
        out = (out.float() + p.float()).to(out.dtype)
    return out


def local_topk(vals_row, k, lo):
    """top-k of a 1-D tensor (value desc, ties -> lower id), global ids = local + lo."""
    thr = torch.topk(vals_row, k).values[-1]
    gt = torch.nonzero(vals_row > thr)[:, 0]
    eq = torch.nonzero(vals_row == thr)[:, 0][: k - len(gt)]
    ids = torch.cat([gt, eq])
    order = sorted(range(len(ids)), key=lambda i: (-float(vals_row[ids[i]]), int(ids[i])))
    ids = ids[torch.tensor(order)]
    return ids + lo, vals_row[ids]


class DraftMirror:
    def __init__(
        self, raw, cfg: DraftConfig, tp: int, embed, lm_head, dt=torch.bfloat16, ar_mode="seq", rope_dt=None, **opts
    ):
        """opts (precision ablations, default = the stock-op decomposition): conv_exact (one rounding per conv, a fused op), score_fp32 (fp32 scores +
        softmax input), norm_exact (RMSNorm of the unrounded residual sum, a fused add-norm)."""
        self.cfg, self.tp, self.dt, self.ar_mode = cfg, tp, dt, ar_mode
        self.o = {"conv_exact": False, "score_fp32": False, "norm_exact": False, **opts}
        self.rope_dt = rope_dt or dt
        self.ranks = [shard_weights({k: v.to(dt) for k, v in raw.items()}, cfg, tp, r) for r in range(tp)]
        self.embed = embed.to(dt)
        self.head = [
            lm_head.to(dt)[s.shard.vocab_lo : s.shard.vocab_lo + s.shard.vocab_per] for s in self.ranks
        ]  # [vocab_per, hidden] each
        self.rings = None

    # -- rings (one HostRing per rank)
    def new_rings(self, lanes, rows: int = LANE_ROWS):
        c, s0 = self.cfg, self.ranks[0].shard
        self.rings = [R.HostRing(c.layers, lanes, c.ring_slots, s0.kv_heads, c.hd, self.dt) for _ in range(self.tp)]
        self.lanes, self.R = lanes, rows  # rows = block rows per lane (D-759: 8 = B 4, 4 = B 8, 2 = B 16)
        self.shift = shift_matrix(lanes, rows, self.dt)
        self.expand = expand_matrix(c, self.dt)
        return self.rings

    # -- D5 -----------------------------------------------------------------------------------------------------------------------------
    def ctx_hidden(self, taps):
        """taps [ntaps, rows, hidden] -> hidden_norm(fc(concat)) [rows, hidden] (replicated on every rank)."""
        c, r0 = self.cfg, self.ranks[0]
        x = taps.permute(1, 0, 2).reshape(taps.shape[1], -1).to(self.dt)
        return rmsnorm(mm(x, r0.fc), r0.hidden_norm, c.eps)

    def ctx_kv(self, ctxh, pos):
        """-> per rank, per layer (k roped [rows, kv_heads, hd], v): ONE matmul per rank over the 5 layers (``w_kv_all``), then k_norm + rope."""
        c = self.cfg
        cos, sin = R.rope_rows(pos, c.hd, c.theta, self.rope_dt)
        out = []
        for rk in self.ranks:
            kv = mm(ctxh, rk.w_kv_all)
            per, kvh = [], rk.shard.kv_heads
            for l in range(c.layers):
                blk = kv[:, l * 2 * kvh * c.hd : (l + 1) * 2 * kvh * c.hd]
                k = rmsnorm(blk[:, : kvh * c.hd].reshape(-1, kvh, c.hd), rk.layers[l].k_norm, c.eps)
                per.append((rope_apply(k, cos, sin), blk[:, kvh * c.hd :].reshape(-1, kvh, c.hd)))
            out.append(per)
        return out

    def append_all(self, taps, p, adv):
        """D5 for all lanes. taps [ntaps, lanes * 8, hidden] in VERIFY layout (row = j * lanes + u); p [lanes] anchor positions of the round;
        adv [lanes] in 1..8. Writes every row at slot (p_u + j) mod RS, then p_u += adv."""
        n, B = taps.shape[1], self.lanes
        assert n == B * self.R
        pos = np.array([p[r % B] + r // B for r in range(n)])
        kv = self.ctx_kv(self.ctx_hidden(taps), pos)
        for rank, per in enumerate(kv):
            ring = self.rings[rank]
            for u in range(B):
                rows = [r for r in range(n) if r % B == u]
                ring.append(u, int(p[u]), [k[rows] for k, _ in per], [v[rows] for _, v in per], int(adv[u]))
        return pos

    def fill(self, taps, p_end, lane):
        """Bulk-load the context of ONE lane (prefill hook / test init): taps [ntaps, m, hidden] of positions [p_end - m, p_end); sets the length counter p_end."""
        m = taps.shape[1]
        pos = np.arange(p_end - m, p_end)
        kv = self.ctx_kv(self.ctx_hidden(taps), pos)
        for rank, per in enumerate(kv):
            ring = self.rings[rank]
            for l, (k, v) in enumerate(per):
                ring.write(l, lane, pos, k, v)
            ring.p[lane] = p_end

    # -- D6 -----------------------------------------------------------------------------------------------------------------------------
    def conv(self, x, kp, base, which):
        """Dynamic grouped 2-tap conv of x [rows, hidden] (lane-major rows): returns (conv(x, delta[which]), delta of the OTHER conv)."""
        c, dt = self.cfg, self.dt
        rows = x.shape[0]
        delta = mm(x, kp).view(rows, 2, c.conv_k, c.ngroups)
        d = delta[:, which]
        assert c.conv_k == 2, "the shift matmul models tap 1 only (the shipped draft has conv_kernel_size 2)"
        return self._conv_core(x, d, base[which]), delta[:, 1 - which]

    def _conv_core(self, x, d, base):
        """sum_k (base[k] + expand(d[:, k])) * x[t - k]: stock decomposition rounds every op to dt; ``conv_exact`` is one fp32 evaluation, one rounding."""
        dt = self.dt
        if self.o["conv_exact"]:
            ex = [mm(d[:, k], self.expand).float() for k in range(2)]
            return (
                (base[0][None].float() + ex[0]) * x.float()
                + (base[1][None].float() + ex[1]) * mm(self.shift, x).float()
            ).to(dt)
        coef = [(base[k][None] + mm(d[:, k], self.expand)).to(dt) for k in range(2)]
        out = (coef[0].float() * x.float()).to(dt)
        return (out.float() + (coef[1].float() * mm(self.shift, x).float()).to(dt).float()).to(dt)

    def conv_finish(self, y, delta1, base):
        return self._conv_core(y, delta1, base[1])

    def attention(self, l, xs, p, cos, sin, mask):
        """xs [rows, hidden] replicated (rows = lanes * 8, lane-major) -> attention output after o_proj + all-reduce. Block K/V are written in place."""
        c, dt, B = self.cfg, self.dt, self.lanes
        parts = []
        for rank, rk in enumerate(self.ranks):
            L, s = rk.layers[l], rk.shard
            qkv = mm(xs, L.w_qkv)
            qd, kd = s.q_heads * c.hd, s.kv_heads * c.hd
            q = rmsnorm(qkv[:, :qd].reshape(-1, s.q_heads, c.hd), L.q_norm, c.eps)
            k = rmsnorm(qkv[:, qd : qd + kd].reshape(-1, s.kv_heads, c.hd), L.k_norm, c.eps)
            v = qkv[:, qd + kd :].reshape(-1, s.kv_heads, c.hd)
            q, k = rope_apply(q, cos, sin), rope_apply(k, cos, sin)
            ring = self.rings[rank]
            o = torch.zeros(B * self.R, s.q_heads, c.hd, dtype=dt)
            for u in range(B):
                rows = slice(u * self.R, (u + 1) * self.R)
                ring.write(l, u, p[u] + np.arange(self.R), k[rows], v[rows])  # in place, before the attention
                for h in range(s.q_heads):
                    kvh = (s.q_lo + h) // c.gqa - s.kv_lo
                    Kr, Vr = ring.K[l, u, :, kvh], ring.V[l, u, :, kvh]  # [rs, hd]
                    sc = q[rows, h].float() @ Kr.float().t() * c.hd**-0.5  # [8, rs] fp32 accumulate
                    sc = sc if self.o["score_fp32"] else sc.to(dt).float()  # stock: the score matmul stores dt
                    pr = (sc + mask[u].float()).softmax(-1).to(dt)
                    o[rows, h] = mm(pr, Vr)
            parts.append(mm(o.reshape(B * self.R, -1), L.w_o))
        return allreduce(parts, self.ar_mode)

    def mlp(self, l, xs):
        parts = []
        for rk in self.ranks:
            L = rk.layers[l]
            gu = mm(xs, L.w_gu)
            g, u = gu[:, : rk.shard.inter_per], gu[:, rk.shard.inter_per :]
            act = (F.silu(g.float()) * u.float()).to(self.dt)
            parts.append(mm(act, L.w_down))
        return allreduce(parts, self.ar_mode)

    def block(self, anchors, p, lo=None):
        """Draft block for lane anchors [lanes] (token ids) at anchor positions p [lanes]; returns hid [lanes, 8, hidden] (post final norm).
        All 8 rows are computed (the device runs a whole 8-row group per lane); a caller may use only 1 + K of them (exact truncation: everything is causal).
        """
        c, dt, B = self.cfg, self.dt, self.lanes
        ids = torch.full((B, self.R), c.mask_id, dtype=torch.long)
        ids[:, 0] = torch.as_tensor(anchors)
        pos = np.array([p[u] + j for u in range(B) for j in range(self.R)])
        cos, sin = R.rope_rows(pos, c.hd, c.theta, self.rope_dt)
        mask = R.additive_mask(
            p, self.R, c.ring_slots, c.window, heads=1, dtype=dt, lo=lo
        )  # [lanes, 8, rs] (rows = block rows; shared by the heads); lo = first valid position per lane (cold lanes)
        res = self.embed[ids.reshape(-1)]
        r0, h = self.ranks[0], None
        for l in range(c.layers):
            L = r0.layers[l]
            if h is None:
                a = rmsnorm(res, L.in_ln, c.eps)
            else:
                res, a = add_norm(h, res, L.in_ln, c.eps, self.o["norm_exact"])
            a, d1 = self.conv(a, L.a_kp, L.a_base, 0)
            o = self.conv_finish(self.attention(l, a, p, cos, sin, mask), d1, L.a_base)
            res, a = add_norm(o, res, L.post_ln, c.eps, self.o["norm_exact"])
            a, d1 = self.conv(a, L.m_kp, L.m_base, 0)
            h = self.conv_finish(self.mlp(l, a), d1, L.m_base)
        return add_norm(h, res, r0.norm, c.eps, self.o["norm_exact"])[1].view(B, self.R, c.hidden)

    # -- selector ------------------------------------------------------------------------------------------------------------------------
    def gather_rows(self, table_name, ids):
        """codebook rows for global ids [n] from the vocab-sharded tables: each rank looks up its own ids (others -> zero), sum over ranks (exact)."""
        outs = []
        for rk in self.ranks:
            t, lo, per = getattr(rk, table_name), rk.shard.vocab_lo, rk.shard.vocab_per
            mine = (ids >= lo) & (ids < lo + per)
            o = t[(ids - lo).clamp(0, per - 1)] * mine[:, None].to(t.dtype)
            outs.append(o)
        return allreduce(outs, "fp32")

    def selector_tables(self, hid, anchors, k):
        """hid [lanes, 8, hidden] -> (cand [B*k, topk] ids, unary [B*k, topk], trans [B*k, pred, cand]): the device-comparable intermediates."""
        c, dt, B = self.cfg, self.dt, self.lanes
        rows = hid[:, 1 : 1 + k].reshape(B * k, c.hidden)
        cand = torch.zeros(B * k, c.topk, dtype=torch.long)
        val = torch.zeros(B * k, c.topk)
        logits = [
            (rows.float() @ self.head[rank].float().t()).to(dt).float() for rank in range(self.tp)
        ]  # per rank [B*k, vocab_per], dt-rounded
        for r in range(B * k):
            cl = []
            for rank, rk in enumerate(self.ranks):
                ids, v = local_topk(logits[rank][r], c.topk, rk.shard.vocab_lo)
                cl += [(float(x), int(i)) for i, x in zip(ids, v)]
            cl.sort(
                key=lambda t: (-t[0], t[1])
            )  # merge: value desc, id asc (shards are contiguous in vocab order, so this is the global tie rule)
            cand[r] = torch.tensor([i for _, i in cl[: c.topk]])
            val[r] = torch.tensor([x for x, _ in cl[: c.topk]])
        unary = val * c.mult
        hp = mm(rows, self.ranks[0].sel_proj)  # [B*k, rank]
        anc = torch.as_tensor(anchors).repeat_interleave(c.topk).view(B, 1, c.topk)
        pred = torch.cat([anc, cand.view(B, k, c.topk)[:, :-1]], 1).reshape(B * k, c.topk)
        pc = self.gather_rows("pred_cb", pred.reshape(-1)).view(B * k, c.topk, -1)
        sc = self.gather_rows("succ_cb", cand.reshape(-1)).view(B * k, c.topk, -1)
        ctx = (pc.float() * hp[:, None, :].float()).to(dt)
        trans = torch.einsum("lpr,lcr->lpc", ctx.float(), sc.float()).to(dt)
        return cand, unary, trans.float()

    def propose(self, hid, anchors, k):
        """hid [lanes, 8, hidden]; returns [lanes, k] proposed ids (row j = 1..k of the block)."""
        B = self.lanes
        cand, unary, trans = self.selector_tables(hid, anchors, k)
        scores = unary[:, None, :] + trans  # [B*k, pred, cand]
        out = torch.zeros(B, k, dtype=torch.long)
        for u in range(B):
            i = int(scores[u * k, 0].argmax())
            out[u, 0] = cand[u * k, i]
            for j in range(1, k):
                i = int(scores[u * k + j, i].argmax())
                out[u, j] = cand[u * k + j, i]
        return out
