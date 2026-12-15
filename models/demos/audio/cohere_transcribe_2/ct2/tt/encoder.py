# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Batched FastConformer encoder of cohere_asr_v2 on 1x2 SPMD Blackhole mesh.

Optimizations:
- Page-aligned mel H2D upload [total_B, 1, Hin, 128] ROW_MAJOR (~2 ms instead of 179 ms).
- On-device expansion of 1D masks & attn_mask (eliminating ~13 ms CPU tilization/H2D).
- Fused SiLU in Subsampler conv0 and pointwise projections (eliminates 3 full DRAM passes).
- Tuned LoFi fp32_dest_acc_en=False MinimalMatmul configs + BFP8 FFN intermediate + SDPA 224x224 LoFi.
- Full persistent-buffer graph ready for end-to-end Encoder + Bridge + Cross-KV Trace Capture.
"""
import os
import torch
import ttnn

from ct2.tt.ops import (
    BF16,
    BFP8,
    BFP4,
    interleave_half_perm,
    llama_rope_tables,
    get_trans_mat,
    prepare_swiglu_weight,
)


def _compute_channel_perm(sd_peek, cfg):
    """Exact weight-only channel permutation sorting the 1280 residual channels by
    estimated amplitude (cum_rms / |out_norm.weight|), grouping all 50x outlier channels
    into the final 16-channel BFP8 shared-exponent group so the other 79/80 groups keep
    full 7-bit BF16-equivalent precision at zero runtime cost.
    """
    e = cfg.enc
    half = e.ff_scale
    lw = sd_peek["encoder.subsampler.linear.weight"].float()
    lb = sd_peek["encoder.subsampler.linear.bias"].float()
    cv = lw.pow(2).sum(1) + lb.pow(2)
    b_sum = lb.clone()
    for i in range(e.layers):
        p = f"encoder.layers.{i}."
        for k in (1, 2):
            w = sd_peek[p + f"feed_forward{k}.down_proj.weight"].float()
            b = sd_peek[p + f"feed_forward{k}.down_proj.bias"].float()
            cv = cv + (half ** 2) * (w.pow(2).sum(1) + b.pow(2))
            b_sum = b_sum + half * b
        wo = sd_peek[p + "self_attn.o_proj.weight"].float()
        bo = sd_peek[p + "self_attn.o_proj.bias"].float()
        cv = cv + wo.pow(2).sum(1) + bo.pow(2)
        b_sum = b_sum + bo
        pw2 = sd_peek[p + "conv.pointwise_conv2.weight"].float()[:, :, 0]
        pw2b = sd_peek[p + "conv.pointwise_conv2.bias"].float()
        cv = cv + pw2.pow(2).sum(1) + pw2b.pow(2)
        b_sum = b_sum + pw2b
    out_nw = sd_peek["encoder.out_norm.weight"].float().abs().clamp(min=1e-4)
    score = (cv.sqrt() + b_sum.abs()) / out_nw
    return torch.argsort(score)


def _compute_channel_perm_v2(sd_peek, cfg):
    """Improved weight-only channel permutation for BFP8 residual stream:
    1. Isolates persistent RMSNorm sink channel(s) (e.g. ch=1276, mag ~6900 in L7..L47)
       into the final 16-channel group (grp 79) alongside the 15 LOWEST downstream-sensitivity
       channels so high-sensitivity channels are never corrupted by the 6900 shared exponent.
    2. Isolates late-spiking channels (normal in L0..L45, spike in L40..L47) into grp 78
       alongside the next 10 lowest-sensitivity channels.
    3. Sorts the remaining 1248 channels (grp 0..77) by estimated amplitude score.
    """
    e = cfg.enc
    d = e.d
    half = e.ff_scale
    lw = sd_peek["encoder.subsampler.linear.weight"].float()
    lb = sd_peek["encoder.subsampler.linear.bias"].float()
    cv = lw.pow(2).sum(1) + lb.pow(2)
    b_sum = lb.clone()
    sens = torch.zeros(d)
    nw_mean = torch.zeros(d)
    for i in range(e.layers):
        p = f"encoder.layers.{i}."
        for k in (1, 2):
            w = sd_peek[p + f"feed_forward{k}.down_proj.weight"].float()
            b = sd_peek[p + f"feed_forward{k}.down_proj.bias"].float()
            cv = cv + (half ** 2) * (w.pow(2).sum(1) + b.pow(2))
            b_sum = b_sum + half * b
        wo = sd_peek[p + "self_attn.o_proj.weight"].float()
        bo = sd_peek[p + "self_attn.o_proj.bias"].float()
        cv = cv + wo.pow(2).sum(1) + bo.pow(2)
        b_sum = b_sum + bo
        pw2 = sd_peek[p + "conv.pointwise_conv2.weight"].float()[:, :, 0]
        pw2b = sd_peek[p + "conv.pointwise_conv2.bias"].float()
        cv = cv + pw2.pow(2).sum(1) + pw2b.pow(2)
        b_sum = b_sum + pw2b
        for nm, ws in (
            ("norm_feed_forward1", ("feed_forward1.gate_proj.weight", "feed_forward1.up_proj.weight")),
            ("norm_self_att", ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")),
            ("norm_conv", ("conv.pointwise_conv1.weight",)),
            ("norm_feed_forward2", ("feed_forward2.gate_proj.weight", "feed_forward2.up_proj.weight")),
        ):
            nw = sd_peek[p + f"{nm}.weight"].float().abs()
            nw_mean += nw / (4 * e.layers)
            w2 = sum(sd_peek[p + wn].float().reshape(-1, d).pow(2).sum(0) for wn in ws).sqrt()
            sens += nw * w2

    out_nw = sd_peek["encoder.out_norm.weight"].float().abs().clamp(min=1e-4)
    score = (cv.sqrt() + b_sum.abs()) / out_nw

    persistent_giants = [c for c in range(d) if out_nw[c] < 0.025 and nw_mean[c] < 0.35]
    late_spikers = [c for c in range(d) if out_nw[c] < 0.025 and nw_mean[c] >= 0.35]
    reserved = set(persistent_giants) | set(late_spikers)
    low_sens = [c for c in torch.argsort(sens).tolist() if c not in reserved]

    need79 = max(0, 16 - len(persistent_giants))
    grp79 = low_sens[:need79] + persistent_giants
    low_sens = low_sens[need79:]

    need78 = max(0, 16 - len(late_spikers))
    grp78 = low_sens[:need78] + late_spikers
    used = set(grp79) | set(grp78)
    rest = [c for c in torch.argsort(score).tolist() if c not in used]
    perm = rest + grp78 + grp79
    assert len(perm) == d and len(set(perm)) == d
    return torch.tensor(perm, dtype=torch.long)


class Subsampler:
    """Batched 3-stage Conv2d subsampler using custom fused Blackhole kernels (conv0+dw0 and dw1)."""

    @staticmethod
    def _build_dw0_shift_mats():
        mats = torch.zeros((6, 32, 32), dtype=torch.bfloat16)
        for w2 in range(1, 17):
            mats[0, w2, 2 * w2 - 1] = 1.0
        for w2 in range(17, 32):
            mats[1, w2, 2 * w2 - 1 - 32] = 1.0
        for w2 in range(0, 16):
            mats[2, w2, 2 * w2] = 1.0
        for w2 in range(16, 32):
            mats[3, w2, 2 * w2 - 32] = 1.0
        for w2 in range(0, 16):
            mats[4, w2, 2 * w2 + 1] = 1.0
        for w2 in range(16, 32):
            mats[5, w2, 2 * w2 + 1 - 32] = 1.0
        return mats.reshape(1, 1, 6 * 32, 32)

    @staticmethod
    def _build_dw1_shift_mats():
        mats = torch.zeros((6, 32, 32), dtype=torch.bfloat16)
        for w3 in range(1, 16):
            mats[0, w3, 2 * w3 - 1] = 1.0
        for w3 in range(0, 16):
            mats[1, w3, 2 * w3] = 1.0
        for w3 in range(0, 16):
            mats[2, w3, 2 * w3 + 1] = 1.0
        for w3 in range(1, 16):
            mats[3, 16 + w3, 2 * w3 - 1] = 1.0
        for w3 in range(0, 16):
            mats[4, 16 + w3, 2 * w3] = 1.0
        for w3 in range(0, 16):
            mats[5, 16 + w3, 2 * w3 + 1] = 1.0
        return mats.reshape(1, 1, 6 * 32, 32)

    def __init__(self, ctx, cons, cfg, B_enc=16, Tp=448, perm=None):
        e = cfg.enc
        self.ctx = ctx
        self.cfg = cfg
        self.B = B_enc
        self.Tp = Tp
        self.Hin = Tp * (2 ** e.n_sub_convs)  # 448 * 8 = 3584
        C, k = e.sub_channels, e.sub_kernel
        assert k == 3 and e.sub_stride == 2 and e.n_sub_convs == 3 and C == 256
        self.C = C
        p = "encoder.subsampler."

        # Pack conv0 weight [C, 1, 3, 3] and bias [C] into single [1, 1, 32, C] TILE matrix
        w0 = cons(p + "layers.0.weight", (C, 1, k, k))
        b0 = cons(p + "layers.0.bias", (C,))
        w0_b0 = torch.zeros((1, 1, 32, C), dtype=torch.bfloat16)
        w0_b0[0, 0, :9, :] = w0.reshape(C, 9).t().bfloat16()
        w0_b0[0, 0, 9, :] = b0.bfloat16()
        self.w0_b0 = ctx.put_rep(w0_b0, BF16)

        # Depthwise + pointwise stages (2 stages)
        self.stages = []
        for s in range(e.n_sub_convs - 1):
            dw, pw = 2 + 3 * s, 3 + 3 * s
            wd = cons(p + f"layers.{dw}.weight", (C, 1, k, k))
            bd = cons(p + f"layers.{dw}.bias", (C,))
            wp = cons(p + f"layers.{pw}.weight", (C, C, 1, 1))
            bp = cons(p + f"layers.{pw}.bias", (C,))
            wd_tt = wd.reshape(C, 9).t().reshape(9, 1, 1, C).expand(9, 1, 32, C).contiguous()
            bd_tt = bd.reshape(1, 1, 1, C).expand(1, 1, 32, C).contiguous()
            self.stages.append({
                "wd": ctx.put_rep(wd_tt, BF16),
                "bd": ctx.put_rep(bd_tt, BF16),
                "wp": ctx.put_rep(wp[:, :, 0, 0].t(), BFP8),
                "bp": ctx.put_rep(bp.reshape(1, 1, 1, C), BF16),
            })

        self.dw0_shift = ctx.put_rep(self._build_dw0_shift_mats(), BF16)
        self.dw1_shift = ctx.put_rep(self._build_dw1_shift_mats(), BF16)

        F = e.mel_bins // (2 ** e.n_sub_convs)  # 16
        self.F = F
        lw = cons(p + "linear.weight", (e.d, C * F))
        lb = cons(p + "linear.bias", (e.d,))
        if perm is not None:
            lw = lw[perm]
            lb = lb[perm]
        lw_perm = lw.reshape(e.d, C, F).permute(0, 2, 1).reshape(e.d, F * C).t().contiguous()
        self.lin_w = ctx.put_rep(lw_perm, BFP8)
        self.lin_b = ctx.put_rep(lb.reshape(1, 1, 1, e.d), BF16)
        self.init_cum_var = lw.float().pow(2).sum(dim=1) + lb.float().pow(2)
        self.silu_act = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)

    def __call__(self, mel_4d_rm, sub_lens, row_mask, next_norm_w=None, Tp_override=None, mm_cfgs=None):
        """mel_4d_rm: [B, 1, Hin_b, 128] ROW_MAJOR bf16; sub_lens: [B, 16] ROW_MAJOR int32; row_mask: [B, 1, Tp_b, 1] TILE.
        Returns [B, 1, Tp_b, d] TILE per chip."""
        ctx = self.ctx
        st0, st1 = self.stages[0], self.stages[1]
        Tp_cur = Tp_override if Tp_override is not None else self.Tp
        cfg_lin = mm_cfgs["lin"] if mm_cfgs is not None else ctx.mm_cfg_enc_n4

        # Stage 0+1 fused: conv0(3x3 s2) + SiLU + mask0 + dw0(3x3 s2) + mask1 -> [B, H2, 32, 256] TILE BFP8
        x = ttnn.fused_subsampler_conv0_dw0(mel_4d_rm, self.w0_b0, st0["wd"], st0["bd"], self.dw0_shift, sub_lens, output_dtype=BFP8)
        x1 = ctx.mm(x, st0["wp"], st0["bp"], dtype=BFP8, cfg=ctx.mm_cfg_sub_pw, fused_activation=self.silu_act)
        ttnn.deallocate(x)

        # Stage 2 fused: mask1 + dw1(3x3 s2) + mask2 -> [B, 1, Tp_cur*16, 256] TILE BFP8
        x2 = ttnn.fused_subsampler_dw1(x1, st1["wd"], st1["bd"], self.dw1_shift, sub_lens)
        ttnn.deallocate(x1)
        x3 = ctx.mm(x2, st1["wp"], st1["bp"], dtype=BFP8, cfg=ctx.mm_cfg_sub_pw, fused_activation=self.silu_act)
        ttnn.deallocate(x2)

        xt_m = ttnn.fused_subsampler_repack(x3, sub_lens, Tp=Tp_cur)
        ttnn.deallocate(x3)
        res_mode = os.environ.get("ENC_RES_BFP8", "mid40")
        res_dt = BFP8 if res_mode in ("1", "all", "ev2", "no_end2", "3of4", "2of3", "sub3", "sub3_7of8") else BF16
        out = ctx.mm(xt_m, self.lin_w, self.lin_b, dtype=res_dt, cfg=cfg_lin)
        ttnn.deallocate(xt_m)
        return out


class Block:
    """One batched FastConformer encoder block on 1x2 SPMD mesh."""

    def __init__(self, ctx, cons, cfg, i, ep_hd, ep_full, cum_var=None, perm=None):
        e = cfg.enc
        self.ctx, self.cfg, self.i = ctx, cfg, i
        d, H, hd, ff = e.d, e.heads, e.head_dim, e.ff
        p = f"encoder.layers.{i}."
        g = lambda n, s: cons(p + n, s)
        half = e.ff_scale

        def _sq_scale(w_in_dn):
            if cum_var is None:
                return None
            cum_rms = cum_var.sqrt()
            in_rms = w_in_dn.float().pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
            raw = (cum_rms / cum_rms.median().clamp(min=1e-6)) * (in_rms.median() / in_rms)
            return raw.clamp(min=0.5, max=32.0).pow(1.5)

        def _put_norm(w_1d):
            return ctx.put_rep(w_1d.reshape(1, 1, 1, d).expand(1, 1, 32, d).contiguous(), BF16)

        norm_raw = {
            n: g(f"{n}.weight", (d,)).float()
            for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2")
        }
        if perm is not None:
            norm_raw = {n: v[perm] for n, v in norm_raw.items()}
        self.norms = {}

        # 1. FF1
        wg1 = g("feed_forward1.gate_proj.weight", (ff, d)).t()
        wu1 = g("feed_forward1.up_proj.weight", (ff, d)).t()
        wd1 = g("feed_forward1.down_proj.weight", (d, ff))
        bg1 = g("feed_forward1.gate_proj.bias", (ff,)).reshape(1, ff)
        bu1 = g("feed_forward1.up_proj.bias", (ff,)).reshape(1, ff)
        bdn1 = g("feed_forward1.down_proj.bias", (d,))
        if perm is not None:
            wg1 = wg1[perm]
            wu1 = wu1[perm]
            wd1 = wd1[perm]
            bdn1 = bdn1[perm]
        s_ff1 = _sq_scale(torch.cat([wg1, wu1], dim=1))
        if s_ff1 is not None:
            self.norms["norm_feed_forward1"] = _put_norm(norm_raw["norm_feed_forward1"] / s_ff1)
            wg1 = wg1.float() * s_ff1[:, None]
            wu1 = wu1.float() * s_ff1[:, None]
        else:
            self.norms["norm_feed_forward1"] = _put_norm(norm_raw["norm_feed_forward1"])
        out_w_dt = BFP4 if (os.environ.get("ENC_BFP4_OUT", "1") == "1" and 2 <= i < 46) else BFP8
        wgu1, bgu1 = prepare_swiglu_weight(wg1, wu1, bg1, bu1)
        ff1_entry = (
            ctx.put_rep(wgu1, BFP8),
            ctx.put_rep(bgu1, BF16),
            ctx.put_rep((half * wd1).t(), out_w_dt),
            ctx.put_rep((half * bdn1).reshape(1, 1, 1, d), BF16),
        )
        if cum_var is not None:
            cum_var.add_((half ** 2) * (wd1.float().pow(2).sum(dim=1) + bdn1.float().pow(2)))

        # 2. Self-Attention
        wq = g("self_attn.q_proj.weight", (H * hd, d))[ep_full]
        wk = g("self_attn.k_proj.weight", (H * hd, d))[ep_full]
        wv = g("self_attn.v_proj.weight", (H * hd, d))
        w_qkv = torch.cat([wq, wk, wv], 0).t()
        wo_raw = g("self_attn.o_proj.weight", (d, H * hd))
        bo_raw = g("self_attn.o_proj.bias", (d,))
        if perm is not None:
            w_qkv = w_qkv[perm]
            wo_raw = wo_raw[perm]
            bo_raw = bo_raw[perm]
        s_sa = _sq_scale(w_qkv)
        if s_sa is not None:
            self.norms["norm_self_att"] = _put_norm(norm_raw["norm_self_att"] / s_sa)
            w_qkv = w_qkv.float() * s_sa[:, None]
        else:
            self.norms["norm_self_att"] = _put_norm(norm_raw["norm_self_att"])
        self.w_qkv = ctx.put_rep(w_qkv, BFP8)
        qn = g("self_attn.q_norm.weight", (hd,))[ep_hd]
        kn = g("self_attn.k_norm.weight", (hd,))[ep_hd]
        self.qn = ctx.put_rep(qn.reshape(1, 1, 1, hd).expand(1, 1, 32, hd).contiguous(), BF16)
        self.kn = ctx.put_rep(kn.reshape(1, 1, 1, hd).expand(1, 1, 32, hd).contiguous(), BF16)
        self.wo = ctx.put_rep(wo_raw.t(), out_w_dt)
        self.bo = ctx.put_rep(bo_raw.reshape(1, 1, 1, d), BF16)
        if cum_var is not None:
            cum_var.add_(wo_raw.float().pow(2).sum(dim=1) + bo_raw.float().pow(2))

        # 3. Conv
        K = e.conv_kernel
        pw1_raw = g("conv.pointwise_conv1.weight", (2 * d, d, 1))[:, :, 0].t()
        pw2_raw = g("conv.pointwise_conv2.weight", (d, d, 1))[:, :, 0]
        pw2_b_raw = g("conv.pointwise_conv2.bias", (d,))
        if perm is not None:
            pw1_raw = pw1_raw[perm]
            pw2_raw = pw2_raw[perm]
            pw2_b_raw = pw2_b_raw[perm]
        s_conv = _sq_scale(pw1_raw)
        if s_conv is not None:
            self.norms["norm_conv"] = _put_norm(norm_raw["norm_conv"] / s_conv)
            pw1_raw = pw1_raw.float() * s_conv[:, None]
        else:
            self.norms["norm_conv"] = _put_norm(norm_raw["norm_conv"])
        self.pw1_w = ctx.put_rep(pw1_raw, BFP8)
        self.pw1_b = ctx.put_rep(g("conv.pointwise_conv1.bias", (2 * d,)).reshape(1, 1, 1, 2 * d), BF16)
        dw = g("conv.depthwise_conv.weight", (d, 1, K))[:, 0, :]
        db = g("conv.depthwise_conv.bias", (d,))
        bn_w, bn_b = g("conv.norm.weight", (d,)), g("conv.norm.bias", (d,))
        bn_m, bn_v = g("conv.norm.running_mean", (d,)), g("conv.norm.running_var", (d,))
        s = bn_w / torch.sqrt(bn_v + e.bn_eps)
        dw_folded = (dw * s[:, None]).t().reshape(K, 1, 1, d).expand(K, 1, 32, d).contiguous()
        db_folded = ((db - bn_m) * s + bn_b).reshape(1, 1, 1, d).expand(1, 1, 32, d).contiguous()
        self.dw_w = ctx.put_rep(dw_folded, BF16)
        self.dw_b = ctx.put_rep(db_folded, BF16)
        self.pw2_w = ctx.put_rep(pw2_raw.t(), out_w_dt)
        self.pw2_b = ctx.put_rep(pw2_b_raw.reshape(1, 1, 1, d), BF16)
        if cum_var is not None:
            cum_var.add_(pw2_raw.float().pow(2).sum(dim=1) + pw2_b_raw.float().pow(2))

        # 4. FF2
        wg2 = g("feed_forward2.gate_proj.weight", (ff, d)).t()
        wu2 = g("feed_forward2.up_proj.weight", (ff, d)).t()
        wd2 = g("feed_forward2.down_proj.weight", (d, ff))
        bg2 = g("feed_forward2.gate_proj.bias", (ff,)).reshape(1, ff)
        bu2 = g("feed_forward2.up_proj.bias", (ff,)).reshape(1, ff)
        bdn2 = g("feed_forward2.down_proj.bias", (d,))
        if perm is not None:
            wg2 = wg2[perm]
            wu2 = wu2[perm]
            wd2 = wd2[perm]
            bdn2 = bdn2[perm]
        s_ff2 = _sq_scale(torch.cat([wg2, wu2], dim=1))
        if s_ff2 is not None:
            self.norms["norm_feed_forward2"] = _put_norm(norm_raw["norm_feed_forward2"] / s_ff2)
            wg2 = wg2.float() * s_ff2[:, None]
            wu2 = wu2.float() * s_ff2[:, None]
        else:
            self.norms["norm_feed_forward2"] = _put_norm(norm_raw["norm_feed_forward2"])
        wgu2, bgu2 = prepare_swiglu_weight(wg2, wu2, bg2, bu2)
        ff2_entry = (
            ctx.put_rep(wgu2, BFP8),
            ctx.put_rep(bgu2, BF16),
            ctx.put_rep((half * wd2).t(), out_w_dt),
            ctx.put_rep((half * bdn2).reshape(1, 1, 1, d), BF16),
        )
        if cum_var is not None:
            cum_var.add_((half ** 2) * (wd2.float().pow(2).sum(dim=1) + bdn2.float().pow(2)))

        self.ff = [ff1_entry, ff2_entry]

    def _ff(self, x, k, enc_ctx, residual=None, res_dt=BF16):
        ctx = self.ctx
        mc = enc_ctx["mm_cfgs"]
        wgu, bgu, wd, bd = self.ff[k]
        h = ctx.mm_swiglu(x, wgu, bgu, dtype=BFP8, cfg=mc["swiglu"])
        out = ctx.mm(h, wd, bd, dtype=res_dt, cfg=mc["down"], residual=residual)
        ttnn.deallocate(h)
        return out

    def _attn(self, x, enc_ctx, residual=None, res_dt=BF16):
        ctx = self.ctx
        e = self.cfg.enc
        mc = enc_ctx["mm_cfgs"]
        q_in, k_in, v = ctx.mm_split(x, self.w_qkv, chunks=3, dim=-e.heads, dtype=BFP8, cfg=mc["qkv"])
        qr, kr, _ = ttnn.fused_qkv_split_norm_rope(
            q_in, self.qn, self.kn, enc_ctx["cos"], enc_ctx["sin"], enc_ctx["trans_mat"],
            num_heads=e.heads, eps=e.eps, output_dtype=BFP8, k_in=k_in)
        ttnn.deallocate(q_in)
        ttnn.deallocate(k_in)
        o = ttnn.transformer.scaled_dot_product_attention(
            qr, kr, v, attn_mask=enc_ctx["attn_mask"], is_causal=False,
            scale=e.head_dim ** -0.5, program_config=enc_ctx["sdpa_cfg"],
            compute_kernel_config=ctx.cc_sdpa_enc)
        ttnn.deallocate(qr)
        ttnn.deallocate(kr)
        ttnn.deallocate(v)
        out = ctx.mm(o, self.wo, self.bo, dtype=res_dt, cfg=mc["pw2"], residual=residual)
        ttnn.deallocate(o)
        return out

    def _conv(self, x, enc_ctx, residual=None, res_dt=BF16):
        ctx = self.ctx
        mc = enc_ctx["mm_cfgs"]
        a, b = ctx.mm_split(x, self.pw1_w, chunks=2, b=self.pw1_b, dtype=BFP8, cfg=mc["pw1"])
        dw_out = ttnn.fused_glu_dwconv1d_silu(
            a, b, enc_ctx.get("row_mask_1d", enc_ctx["row_mask"]), self.dw_w, self.dw_b, enc_ctx["shift_mats"], output_dtype=BFP8
        )
        ttnn.deallocate(a)
        ttnn.deallocate(b)
        out = ctx.mm(dw_out, self.pw2_w, self.pw2_b, dtype=res_dt, cfg=mc["pw2"], residual=residual)
        ttnn.deallocate(dw_out)
        return out

    def __call__(self, x, enc_ctx):
        e = self.cfg.enc
        n = self.norms
        res_mode = enc_ctx["res_mode"]
        if res_mode in ("1", "all"):
            r_mid = r_end = BFP8
        elif res_mode == "no_end2":
            r_mid = r_end = BFP8 if self.i < 46 else BF16
        elif res_mode == "mid42":
            r_mid = r_end = BFP8 if (2 <= self.i < 46) else BF16
        elif res_mode == "mid40":
            r_mid = r_end = BFP8 if (4 <= self.i < 44) else BF16
        elif res_mode == "3of4":
            r_mid = r_end = BFP8 if (self.i < 46 and (self.i % 4 != 3)) else BF16
        elif res_mode == "2of3":
            r_mid = r_end = BFP8 if (self.i < 46 and (self.i % 3 != 2)) else BF16
        elif res_mode == "sub3":
            r_mid = BFP8 if self.i < 46 else BF16
            r_end = BF16
        elif res_mode == "sub3_7of8":
            r_mid = BFP8 if self.i < 46 else BF16
            r_end = BFP8 if (self.i < 46 and (self.i % 2 == 0)) else BF16
        elif res_mode == "ev2":
            r_mid = r_end = BFP8 if (self.i % 2 == 0) else BF16
        else:
            r_mid = r_end = BF16

        h = ttnn.fused_rmsnorm(x, n["norm_feed_forward1"], eps=e.eps, output_dtype=BFP8)
        x2 = self._ff(h, 0, enc_ctx, residual=x, res_dt=r_mid)
        ttnn.deallocate(h); ttnn.deallocate(x); x = x2

        h = ttnn.fused_rmsnorm(x, n["norm_self_att"], eps=e.eps, output_dtype=BFP8)
        x2 = self._attn(h, enc_ctx, residual=x, res_dt=r_mid)
        ttnn.deallocate(h); ttnn.deallocate(x); x = x2

        h = ttnn.fused_rmsnorm(x, n["norm_conv"], eps=e.eps, output_dtype=BFP8)
        x2 = self._conv(h, enc_ctx, residual=x, res_dt=r_mid)
        ttnn.deallocate(h); ttnn.deallocate(x); x = x2

        h = ttnn.fused_rmsnorm(x, n["norm_feed_forward2"], eps=e.eps, output_dtype=BFP8)
        x2 = self._ff(h, 1, enc_ctx, residual=x, res_dt=r_end)
        ttnn.deallocate(h); ttnn.deallocate(x)
        return x2


class BatchedEncoder:
    """Full batched encoder (Subsampler + 48 blocks + out_norm) with persistent trace buffers."""

    @staticmethod
    def _build_shift_mats():
        """Build 16 exact 32x32 0/1 shift tiles [1, 1, 16*32, 32] for fused k=9 depthwise conv1d."""
        mats = torch.zeros((16, 32, 32), dtype=torch.bfloat16)
        for m in range(1, 5):
            for r in range(m, 32):
                mats[2 * (m - 1), r, r - m] = 1.0
            for r in range(0, m):
                mats[2 * (m - 1) + 1, r, 32 - m + r] = 1.0
        for m in range(1, 5):
            for r in range(0, 32 - m):
                mats[8 + 2 * (m - 1), r, r + m] = 1.0
            for r in range(32 - m, 32):
                mats[8 + 2 * (m - 1) + 1, r, r - (32 - m)] = 1.0
        return mats.reshape(1, 1, 16 * 32, 32)

    def __init__(self, ctx, cons, cfg, B_enc=55, B_enc_small=11, Tp=448, buckets=(224, 320, 352, 384, 416, 448), n_dev_slots=1):
        self.ctx = ctx
        self.cfg = cfg
        self.B_enc = B_enc
        self.B_enc_small = B_enc_small
        self.Tp = Tp
        self.n_dev_slots = n_dev_slots
        self.buckets = tuple(sorted(set(b for b in buckets if b <= Tp) | {Tp}))
        e = cfg.enc
        ep_hd, ep_full = interleave_half_perm(e.heads, e.head_dim)
        perm_env = os.environ.get("ENC_CHAN_PERM", "2")
        if perm_env == "2":
            perm = _compute_channel_perm_v2(cons.sd, cfg)
        elif perm_env == "1":
            perm = _compute_channel_perm(cons.sd, cfg)
        else:
            perm = None
        self.sub = Subsampler(ctx, cons, cfg, B_enc=B_enc, Tp=Tp, perm=perm)
        use_sq = os.environ.get("ENC_SMOOTHQUANT", "0") == "1"
        cum_var = self.sub.init_cum_var.clone() if use_sq else None
        self.blocks = [Block(ctx, cons, cfg, i, ep_hd, ep_full, cum_var=cum_var, perm=perm) for i in range(e.layers)]
        out_norm_raw = cons("encoder.out_norm.weight", (e.d,)).float()
        if perm is not None:
            out_norm_raw = out_norm_raw[perm]
        self.out_norm = ctx.put_rep(out_norm_raw.reshape(1, 1, 1, e.d), BF16)
        self.enc_rot = perm

        cos_full, sin_full = llama_rope_tables(Tp, e.head_dim, e.rope_theta)
        self.trans_mat = ctx.put_rep(get_trans_mat(), BF16)
        self.shift_mats = ctx.put_rep(self._build_shift_mats(), BFP8)

        # Per-bucket persistent device buffers, RoPE slices, matmul/SDPA configs & trace IDs
        nd = ctx.num_devices
        total_B = nd * B_enc
        Hin = self.sub.Hin
        sub_factor = 2 ** e.n_sub_convs
        sdpa_k_map = {b: (b if b in (384, 448) else 224) for b in self.buckets}
        self._bkt = {}
        for Tp_b in self.buckets:
            Hin_b = Tp_b * sub_factor
            Ht_b = Tp_b // 32
            k_chunk = sdpa_k_map.get(Tp_b, ((Tp_b // 2 + 31) // 32) * 32)
            cos_b = ctx.put_rep(cos_full[:Tp_b].reshape(1, 1, Tp_b, e.head_dim), BF16)
            sin_b = ctx.put_rep(sin_full[:Tp_b].reshape(1, 1, Tp_b, e.head_dim), BF16)
            mm_cfgs_b = ctx.enc_mm_cfgs(Ht_b)
            sdpa_cfg_b = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=ctx.grid,
                q_chunk_size=Tp_b, k_chunk_size=k_chunk, exp_approx_mode=True,
            )
            zeros_attn_b = ctx.put_rep(torch.zeros((B_enc, 1, 32, Tp_b), dtype=torch.bfloat16), BFP4)
            tp_arange_b = torch.arange(Tp_b, dtype=torch.int64)[None, :]
            slots_b = []
            for _ in range(n_dev_slots):
                slots_b.append({
                    "Tp": Tp_b,
                    "Hin": Hin_b,
                    "Ht": Ht_b,
                    "cos": cos_b,
                    "sin": sin_b,
                    "mm_cfgs": mm_cfgs_b,
                    "sdpa_cfg": sdpa_cfg_b,
                    "zeros_attn": zeros_attn_b,
                    "in_mel": ctx.put_shard(torch.zeros((total_B, 1, Hin_b, e.mel_bins), dtype=torch.bfloat16), BF16, ttnn.ROW_MAJOR_LAYOUT),
                    "in_sub_lens": ctx.put_shard(torch.zeros((total_B, 16), dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                    "in_row_mask_rm": ctx.put_shard(torch.ones((total_B, 1, 1, Tp_b), dtype=torch.bfloat16), BF16, ttnn.ROW_MAJOR_LAYOUT),
                    "in_attn_mask_rm": ctx.put_shard(torch.zeros((total_B, 1, 1, Tp_b), dtype=torch.bfloat16), BF16, ttnn.ROW_MAJOR_LAYOUT),
                    "in_pool_bidx": ctx.put_shard(torch.zeros((total_B,), dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                    "tp_arange": tp_arange_b,
                    "trace_id": None,
                })
            b_entry = dict(slots_b[0])
            b_entry["slots"] = slots_b
            self._bkt[Tp_b] = b_entry

        # Aliases for backward compatibility (full Tp bucket)
        b_full = self._bkt[Tp]
        self._dev_slots = b_full["slots"]
        self.cos = b_full["cos"]
        self.sin = b_full["sin"]
        self.sdpa_cfg = b_full["sdpa_cfg"]
        self.in_mel = b_full["in_mel"]
        self.in_sub_lens = b_full["in_sub_lens"]
        self.in_row_mask_rm = b_full["in_row_mask_rm"]
        self.in_attn_mask_rm = b_full["in_attn_mask_rm"]
        self.in_pool_bidx = b_full["in_pool_bidx"]
        self._zeros_attn = b_full["zeros_attn"]

        # Small-batch persistent device slot for fast startup & zero-waste tail drain (B_enc_small, Tp=448)
        total_B_sm = nd * B_enc_small
        self._sm_slot = {
            "Tp": Tp,
            "Hin": Hin,
            "Ht": Tp // 32,
            "cos": b_full["cos"],
            "sin": b_full["sin"],
            "mm_cfgs": ctx.enc_mm_cfgs(Tp // 32, big=False),
            "sdpa_cfg": b_full["sdpa_cfg"],
            "zeros_attn": ctx.put_rep(torch.zeros((B_enc_small, 1, 32, Tp), dtype=torch.bfloat16), BFP4),
            "in_mel": ctx.put_shard(torch.zeros((total_B_sm, 1, Hin, e.mel_bins), dtype=torch.bfloat16), BF16, ttnn.ROW_MAJOR_LAYOUT),
            "in_sub_lens": ctx.put_shard(torch.zeros((total_B_sm, 16), dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            "in_row_mask_rm": ctx.put_shard(torch.ones((total_B_sm, 1, 1, Tp), dtype=torch.bfloat16), BF16, ttnn.ROW_MAJOR_LAYOUT),
            "in_attn_mask_rm": ctx.put_shard(torch.zeros((total_B_sm, 1, 1, Tp), dtype=torch.bfloat16), BF16, ttnn.ROW_MAJOR_LAYOUT),
            "in_pool_bidx": ctx.put_shard(torch.zeros((total_B_sm,), dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            "tp_arange": b_full["tp_arange"],
            "trace_id": None,
        }
        self._sm_zeros_attn = self._sm_slot["zeros_attn"]

        # Reusable flat host staging buffers (sliced zero-copy per bucket Tp_b!)
        self.n_stage_bufs = 6
        self._stage_bufs = []
        for _ in range(self.n_stage_bufs):
            self._stage_bufs.append({
                "mel_raw": torch.zeros((total_B * Hin * e.mel_bins,), dtype=torch.bfloat16),
                "sl": torch.zeros((total_B, 16), dtype=torch.int32),
                "rm_raw": torch.ones((total_B * Tp,), dtype=torch.bfloat16),
                "am_raw": torch.zeros((total_B * Tp,), dtype=torch.bfloat16),
            })

        # Small-batch host staging buffer
        self._sm_stage = {
            "mel_raw": torch.zeros((total_B_sm * Hin * e.mel_bins,), dtype=torch.bfloat16),
            "sl": torch.zeros((total_B_sm, 16), dtype=torch.int32),
            "rm_raw": torch.ones((total_B_sm * Tp,), dtype=torch.bfloat16),
            "am_raw": torch.zeros((total_B_sm * Tp,), dtype=torch.bfloat16),
        }

        self._tp_arange = b_full["tp_arange"]
        self._trace_id = None

    def _run_enc_and_fill_graph(self, decoder, slot_dict=None, B_override=None, zeros_attn=None):
        """Pure on-device graph: expand masks -> Subsampler -> 48 blocks -> out_norm -> bridge -> cross-KV fill."""
        ctx = self.ctx
        sd = slot_dict if slot_dict is not None else self._bkt[self.Tp]
        B = B_override if B_override is not None else self.B_enc
        za = zeros_attn if zeros_attn is not None else sd["zeros_attn"]
        Tp = sd["Tp"]
        mm_cfgs = sd["mm_cfgs"]

        row_mask = ttnn.tilize_with_zero_padding(ttnn.reshape(sd["in_row_mask_rm"], (B, 1, Tp, 1)))
        am_1d = ttnn.tilize_with_zero_padding(sd["in_attn_mask_rm"], output_dtype=BFP4)  # [B, 1, 1, Tp] TILE BFP4
        attn_mask = ttnn.add(za, am_1d, dtype=BFP4)
        ttnn.deallocate(am_1d)

        x = self.sub(sd["in_mel"], sd["in_sub_lens"], row_mask, Tp_override=Tp, mm_cfgs=mm_cfgs)
        res_mode = os.environ.get("ENC_RES_BFP8", "mid40")

        enc_ctx = {
            "B": B,
            "Tp": Tp,
            "row_mask": row_mask,
            "row_mask_1d": sd["in_row_mask_rm"],
            "attn_mask": attn_mask,
            "cos": sd["cos"],
            "sin": sd["sin"],
            "trans_mat": self.trans_mat,
            "shift_mats": self.shift_mats,
            "sdpa_cfg": sd["sdpa_cfg"],
            "mm_cfgs": mm_cfgs,
            "res_mode": res_mode,
        }
        for blk in self.blocks:
            x = blk(x, enc_ctx)

        x_m = ttnn.multiply(x, row_mask)
        ttnn.deallocate(x)
        enc_out = ctx.rmsnorm(x_m, self.out_norm, self.cfg.enc.eps)
        ttnn.deallocate(x_m)
        ttnn.deallocate(row_mask)
        ttnn.deallocate(attn_mask)

        # Fill decoder cross-KV pool directly inside the same trace!
        decoder.fill_cross_kv_from_dev_bidx(enc_out, sd["in_pool_bidx"], mm_cfgs=mm_cfgs)
        ttnn.deallocate(enc_out)

    def warmup_eager(self, decoder):
        """Compile and cache all encoder+bridge+crossKV programs (all Tp buckets + small) before any trace is active."""
        for Tp_b in self.buckets:
            bkt = self._bkt[Tp_b]
            self._run_enc_and_fill_graph(decoder, bkt, self.B_enc, bkt["zeros_attn"])
        self._run_enc_and_fill_graph(decoder, self._sm_slot, self.B_enc_small, self._sm_slot["zeros_attn"])
        ttnn.synchronize_device(self.ctx.mesh)

    def capture_trace_only(self, decoder):
        """Capture one trace per (Tp bucket, dev_slot) and the small-batch trace."""
        for Tp_b in self.buckets:
            for ds in self._bkt[Tp_b]["slots"]:
                if ds["trace_id"] is None:
                    tid = ttnn.begin_trace_capture(self.ctx.mesh, cq_id=0)
                    self._run_enc_and_fill_graph(decoder, ds, self.B_enc, ds["zeros_attn"])
                    ttnn.end_trace_capture(self.ctx.mesh, tid, cq_id=0)
                    ttnn.synchronize_device(self.ctx.mesh, cq_id=0)
                    ds["trace_id"] = tid
            self._bkt[Tp_b]["trace_id"] = self._bkt[Tp_b]["slots"][0]["trace_id"]
        self._trace_id = self._bkt[self.Tp]["slots"][0]["trace_id"]
        if self._sm_slot["trace_id"] is None:
            tid = ttnn.begin_trace_capture(self.ctx.mesh, cq_id=0)
            self._run_enc_and_fill_graph(decoder, self._sm_slot, self.B_enc_small, self._sm_slot["zeros_attn"])
            ttnn.end_trace_capture(self.ctx.mesh, tid, cq_id=0)
            ttnn.synchronize_device(self.ctx.mesh, cq_id=0)
            self._sm_slot["trace_id"] = tid

    def capture_trace(self, decoder):
        if self._bkt[self.Tp]["slots"][0]["trace_id"] is not None:
            return
        self.warmup_eager(decoder)
        self.capture_trace_only(decoder)

    def release_trace(self):
        for Tp_b in self.buckets:
            for ds in self._bkt[Tp_b]["slots"]:
                if ds["trace_id"] is not None:
                    ttnn.release_trace(self.ctx.mesh, ds["trace_id"])
                    ds["trace_id"] = None
            self._bkt[Tp_b]["trace_id"] = None
        if self._sm_slot["trace_id"] is not None:
            ttnn.release_trace(self.ctx.mesh, self._sm_slot["trace_id"])
            self._sm_slot["trace_id"] = None
        self._trace_id = None

    def _pack_into_stage(self, stg, mels, L_mels, releases=None, Tp_b=None):
        """Pack mel chunks + masks into contiguous bucket slice and wrap as host mesh shards."""
        e = self.cfg.enc
        ctx = self.ctx
        Hin_max = self.sub.Hin
        cur_B = len(mels)
        L_eff = []
        T_valids = []
        max_tv = 1
        for L in L_mels:
            Le = min(int(L), Hin_max)
            tv = min(e.sub_len(Le), self.Tp)
            L_eff.append(Le)
            T_valids.append(tv)
            if tv > max_tv:
                max_tv = tv

        if Tp_b is None:
            Tp_b = next((b for b in self.buckets if b >= max_tv), self.Tp)
        bkt = self._bkt[Tp_b]
        Hin_b = bkt["Hin"]

        mel_buf = stg["mel_raw"][:cur_B * Hin_b * e.mel_bins].view(cur_B, 1, Hin_b, e.mel_bins)
        rm_buf = stg["rm_raw"][:cur_B * Tp_b].view(cur_B, 1, 1, Tp_b)
        am_buf = stg["am_raw"][:cur_B * Tp_b].view(cur_B, 1, 1, Tp_b)

        for i, (m, Le) in enumerate(zip(mels, L_eff)):
            nc = min(int(m.shape[0]), Le, Hin_b)
            if nc > 0:
                mel_buf[i, 0, :nc, :] = m[:nc] if m.dtype == torch.bfloat16 else m[:nc].bfloat16()
            z_end = min(nc + 4, Hin_b)
            if nc < z_end:
                mel_buf[i, 0, nc:z_end, :].zero_()
            if releases is not None and releases[i] is not None:
                releases[i]()

        curL = torch.tensor(L_eff, dtype=torch.int64)
        sl = stg["sl"]
        sl[:, 0] = curL.to(torch.int32)
        for st_idx in range(1, e.n_sub_convs + 1):
            curL = (curL + 2 - 3) // 2 + 1
            sl[:, st_idx] = curL.to(torch.int32)

        tv_t = torch.tensor(T_valids, dtype=torch.int64)
        valid = bkt["tp_arange"] < tv_t[:, None]
        rm_buf.copy_(valid.to(torch.bfloat16).reshape(-1, 1, 1, Tp_b))
        am_buf.copy_(torch.where(valid, 0.0, -1e4).to(torch.bfloat16).reshape(-1, 1, 1, Tp_b))
        h_mel = ctx.make_host_shard(mel_buf, BF16, ttnn.ROW_MAJOR_LAYOUT)
        h_sl = ctx.make_host_shard(sl, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        h_rm = ctx.make_host_shard(rm_buf, BF16, ttnn.ROW_MAJOR_LAYOUT)
        h_am = ctx.make_host_shard(am_buf, BF16, ttnn.ROW_MAJOR_LAYOUT)
        return (h_mel, h_sl, h_rm, h_am, T_valids, Tp_b)

    def prepare_batch_host(self, buf_idx, mels, L_mels, releases=None, Tp_b=None):
        """Pure-CPU host buffer packing (100% thread-safe; releases shared mel slots immediately!)."""
        return self._pack_into_stage(self._stage_bufs[buf_idx], mels, L_mels, releases, Tp_b=Tp_b)

    def start_h2d_big(self, prep, dev_slot, pool_slots, cq_id=1):
        """Enqueue H2D transfer of a packed big batch into its bucket's device slot."""
        h_mel, h_sl, h_rm, h_am, _, Tp_b = prep
        ds = self._bkt[Tp_b]["slots"][dev_slot % self.n_dev_slots]
        h_bidx = self.ctx.make_host_shard(torch.tensor(pool_slots, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(h_mel, ds["in_mel"], cq_id=cq_id)
        ttnn.copy_host_to_device_tensor(h_sl, ds["in_sub_lens"], cq_id=cq_id)
        ttnn.copy_host_to_device_tensor(h_rm, ds["in_row_mask_rm"], cq_id=cq_id)
        ttnn.copy_host_to_device_tensor(h_am, ds["in_attn_mask_rm"], cq_id=cq_id)
        ttnn.copy_host_to_device_tensor(h_bidx, ds["in_pool_bidx"], cq_id=cq_id)
        return h_bidx

    def execute_big_slot(self, dev_slot, decoder, use_trace=True, Tp_b=None):
        """Execute big encoder+bridge+crossKV on CQ0 for (bucket Tp_b, dev_slot)."""
        ds = self._bkt[Tp_b if Tp_b is not None else self.Tp]["slots"][dev_slot % self.n_dev_slots]
        if use_trace:
            if ds["trace_id"] is None:
                self.capture_trace(decoder)
            ttnn.execute_trace(self.ctx.mesh, ds["trace_id"], cq_id=0, blocking=False)
        else:
            self._run_enc_and_fill_graph(decoder, ds, self.B_enc, ds["zeros_attn"])

    def launch_prepared_batch(self, prep, pool_slots, decoder, use_trace=True, dev_slot=0, cq_id=0):
        """Synchronous-queue helper: H2D + execute big bucket batch on `cq_id=0`."""
        self.start_h2d_big(prep, dev_slot, pool_slots, cq_id=cq_id)
        self.execute_big_slot(dev_slot, decoder, use_trace=use_trace, Tp_b=prep[5])
        return prep[4]

    def encode_and_fill_small(self, mels, L_mels, pool_slots, decoder, use_trace=True, releases=None):
        """Pack, H2D, and execute small-batch (B_enc_small) encoder+bridge+crossKV on CQ0."""
        h_mel, h_sl, h_rm, h_am, T_valids, _ = self._pack_into_stage(
            self._sm_stage, mels, L_mels, releases, Tp_b=self.Tp)
        ds = self._sm_slot
        h_bidx = self.ctx.make_host_shard(torch.tensor(pool_slots, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(h_mel, ds["in_mel"], cq_id=0)
        ttnn.copy_host_to_device_tensor(h_sl, ds["in_sub_lens"], cq_id=0)
        ttnn.copy_host_to_device_tensor(h_rm, ds["in_row_mask_rm"], cq_id=0)
        ttnn.copy_host_to_device_tensor(h_am, ds["in_attn_mask_rm"], cq_id=0)
        ttnn.copy_host_to_device_tensor(h_bidx, ds["in_pool_bidx"], cq_id=0)
        if use_trace:
            if ds["trace_id"] is None:
                self.capture_trace(decoder)
            ttnn.execute_trace(self.ctx.mesh, ds["trace_id"], cq_id=0, blocking=False)
        else:
            self._run_enc_and_fill_graph(decoder, ds, self.B_enc_small, ds["zeros_attn"])
        return T_valids

    def encode_and_fill_batch(self, mels, L_mels, pool_slots, decoder, use_trace=True, Tp_b=None):
        """Copy mel batch & tiny masks to persistent buffers and execute traced Encoder+Bridge+CrossKV fill."""
        prep = self.prepare_batch_host(0, mels, L_mels, Tp_b=Tp_b)
        return self.launch_prepared_batch(prep, pool_slots, decoder, use_trace=use_trace)
