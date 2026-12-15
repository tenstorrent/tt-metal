# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""High-throughput batched, traceable FastConformer encoder for cohere_asr_v2 on one Blackhole chip.

Key optimizations:
- Custom Blackhole TT-Metal kernels via ttnn.generic_op:
  * Sub012FusedOp: Fused Subsampler Stage 0 + Stage 1 + Stage 2 (rolling L1 ring buffers, zero DRAM for
    Stage 0 and Stage 1) writing the Stage-2 output directly as L1 TILE.
  * QKNormRoPEOp: 5-op fused QKV head split + Q/K RMSNorm + Llama RoPE with V bypass in L1.
  * DW1DOp: Zero-tilize 6-cg depthwise 1D conv (k=9, pad=4, C=768) + bias + SiLU reading TILE L1 directly.
  * AddRMSNormOp: Fused in-place residual add + RMSNorm of the next sub-layer.
- 6-segment hardware SFPLUTFP32 SiLU and Sigmoid approximations in Blackhole SFPU headers.
- Full L1 SRAM resident activation path with 110-core 2D multicast LoFi matmuls and in-place residual adds.
- Flash SDPA with a Q chunk of about Tp/2 and a single K chunk covering Tp (exp_approx_mode=True).
- Entire encoder (Subsampler + all Blocks + out_norm + cross-KV fill) captured in TT-NN traces, one per
  length bucket (Tp = 384, 416, 448) and device input buffer set.
"""
import torch
import ttnn

from ct2.tt.ops import (
    BF16,
    BFP8,
    DRAM,
    L1,
    to_interleaved_rows,
    to_interleaved_vec,
    make_llama_rope_tables,
    make_llama_trans_mat,
)
from ct2.tt.kernels_op import Sub012FusedOp, DW1DOp, QKNormRoPEOp, AddRMSNormOp

DEFAULT_TP = 448


def _pack_glu_wb(w0_kn, b0_n, w1_kn, b1_n, num_cols, half_pcn):
    """Interleave [w0, w1] and [b0, b1] per core column for fused 2D-mcast SwiGLU/GLU."""
    K, N_half = w0_kn.shape
    N_pad = num_cols * half_pcn * 32
    w0_p = torch.zeros((K, N_pad), dtype=w0_kn.dtype)
    w1_p = torch.zeros((K, N_pad), dtype=w1_kn.dtype)
    b0_p = torch.zeros((N_pad,), dtype=b0_n.dtype)
    b1_p = torch.zeros((N_pad,), dtype=b1_n.dtype)
    w0_p[:, :N_half] = w0_kn
    w1_p[:, :N_half] = w1_kn
    b0_p[:N_half] = b0_n
    b1_p[:N_half] = b1_n
    cw = half_pcn * 32
    w_cols, b_cols = [], []
    for c in range(num_cols):
        s, e = c * cw, (c + 1) * cw
        w_cols.append(w0_p[:, s:e])
        w_cols.append(w1_p[:, s:e])
        b_cols.append(b0_p[s:e])
        b_cols.append(b1_p[s:e])
    return torch.cat(w_cols, dim=1).contiguous(), torch.cat(b_cols, dim=0).contiguous()


def _make_2d_mcast_cfg(Mt, Kt, Nt, max_gx, max_gy, fused_act=None, fp32_acc=False, cb_budget=750_000, in0_bfp8=False, out_bfp8=False):
    """Choose a balanced 2D multicast matmul program config for [Mt, Kt] @ [Kt, Nt] tiles.
    Minimizes per_core_N across up to max_gx columns (supporting non-divisor Nt for full 110-core utilization).
    """
    per_core_N = -(-Nt // min(max_gx, Nt))
    gx = -(-Nt // per_core_N)
    gy = min(max_gy, Mt)
    per_core_M = -(-Mt // gy)
    in0_b = 1088 if in0_bfp8 else 2048
    in1_b = 1088
    out_b = (4096 if fp32_acc else 2048) + (1088 if out_bfp8 else 2048)
    bw = 1
    for cand in (12, 8, 6, 4, 3, 2, 1):
        if Kt % cand == 0 and cand <= Kt:
            cb_est = per_core_M * cand * 2 * in0_b + cand * per_core_N * 2 * in1_b + per_core_M * per_core_N * out_b
            if cb_est < cb_budget:
                bw = cand
                break
    max_sub = 4 if fp32_acc else 8
    best_h, best_w = 1, 1
    for sw in range(min(per_core_N, max_sub), 0, -1):
        if per_core_N % sw != 0:
            continue
        for sh in range(min(per_core_M, max_sub // sw), 0, -1):
            if per_core_M % sh == 0 and sh * sw > best_h * best_w:
                best_h, best_w = sh, sw
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=bw,
        out_subblock_h=best_h,
        out_subblock_w=best_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=fused_act,
    )


class Subsampler:
    def __init__(self, chip, cons, cfg):
        e = cfg.enc
        self.chip, self.cfg = chip, cfg
        C, k = e.sub_channels, e.sub_kernel
        assert k == 3 and e.sub_stride == 2 and C == 256
        p = "encoder.subsampler."
        n = e.n_sub_convs
        idx = [0]
        for i in range(n - 1):
            idx += [2 + 3 * i, 3 + 3 * i]

        w0 = cons(p + "layers.0.weight", (C, 1, k, k))
        b0 = cons(p + "layers.0.bias", (C,))
        w0_fold = torch.zeros((1, 1, 32, C), dtype=torch.bfloat16)
        for kh in range(k):
            for kw in range(k):
                w0_fold[0, 0, kh * k + kw, :] = w0[:, 0, kh, kw].to(torch.bfloat16)
        w0_fold[0, 0, 9, :] = b0.to(torch.bfloat16)
        self.w0_tile = chip.put(w0_fold, BF16)

        self.stages = []
        for i in range(n - 1):
            dw, pw = idx[1 + 2 * i], idx[2 + 2 * i]
            wd = cons(p + f"layers.{dw}.weight", (C, 1, k, k))
            bd = cons(p + f"layers.{dw}.bias", (C,))
            wp = cons(p + f"layers.{pw}.weight", (C, C, 1, 1))[:, :, 0, 0].t().contiguous().reshape(1, 1, C, C)
            bp = cons(p + f"layers.{pw}.bias", (C,))
            # Compact [1, 11*256] RM BF16: 1 page (5,632B) = 9 DW taps + DW bias + PW bias (32x less DRAM than 88 tiles!)
            wbp_rm = torch.empty((11, C), dtype=torch.bfloat16)
            for kh in range(k):
                for kw in range(k):
                    wbp_rm[kh * k + kw] = wd[:, 0, kh, kw].to(torch.bfloat16)
            wbp_rm[9] = bd.to(torch.bfloat16)
            wbp_rm[10] = bp.to(torch.bfloat16)
            self.stages.append((
                chip.put(wbp_rm.reshape(1, 11 * C), BF16, ttnn.ROW_MAJOR_LAYOUT),
                chip.put(wp, BF16),
            ))

        F = e.mel_bins // (2 ** n)
        lw = cons(p + "linear.weight", (e.d, C * F))
        self.lin_w = chip.put_w(lw.reshape(e.d, C, F).permute(0, 2, 1).reshape(e.d, F * C).t())
        self.lin_b = chip.put(cons(p + "linear.bias", (e.d,)).reshape(1, e.d), BF16)
        self.F = F
        self.n = n
        self.C = C

        self.sub012_op = Sub012FusedOp(chip.mesh)

    @staticmethod
    def out_len(n, layers):
        for _ in range(layers):
            n = (n + 2 - 3) // 2 + 1
        return n

    def forward_device(self, mel_rm, L0_tt, L1_pair_tt, L2_pair_tt, B, Tp, pcfgs=None):
        """Pure device-only Subsampler forward (traceable!). Returns [1, 1, B*Tp, d] bf16 TILE in L1."""
        c = self.chip
        Hin = Tp * (2 ** self.n)
        H, W, C = Hin, self.cfg.enc.mel_bins, self.C

        # Fully Fused Stage 0 + Stage 1 + Stage 2 -> direct L1 TILE [1, 1, B*Tp, W*C] (zero DRAM for Stage 0 & 1!)
        wbp1_rm, wp1 = self.stages[0]
        wbp2_rm, wp2 = self.stages[1]
        xt = self.sub012_op(
            mel_rm, self.w0_tile, wbp1_rm, wp1, wbp2_rm, wp2, L1_pair_tt, L2_pair_tt, B, H, W, output_mem_config=L1
        )
        out = c.linear(
            xt, self.lin_w, self.lin_b,
            program_config=pcfgs["pcfg_sub_out"] if pcfgs else None,
            memory_config=L1,
            cc=c.cc_lofi_bf16,
        )
        ttnn.deallocate(xt)
        return out


class Block:
    """One FastConformer block operating on L1-resident packed 2D activations [1, 1, B*Tp, d]."""

    def __init__(self, chip, cons, cfg, i, dw1d_op, enc_cc=None, ff_cc=None, bfp8_ff=True):
        e = cfg.enc
        self.chip, self.cfg, self.i = chip, cfg, i
        self.dw1d_op = dw1d_op
        self.enc_cc = chip.cc if enc_cc is None else enc_cc
        self.ff_cc = chip.cc_lofi_bf16 if ff_cc is None else ff_cc
        self.bfp8_ff = bfp8_ff
        d, H, hd, ff = e.d, e.heads, e.head_dim, e.ff
        p = f"encoder.layers.{i}."
        g = lambda n, s: cons(p + n, s)
        put, putw = chip.put, chip.put_w
        half = e.ff_scale

        self.ff = []
        for name in ("feed_forward1", "feed_forward2"):
            wg = g(f"{name}.gate_proj.weight", (ff, d))
            wu = g(f"{name}.up_proj.weight", (ff, d))
            wd = g(f"{name}.down_proj.weight", (d, ff))
            bg = g(f"{name}.gate_proj.bias", (ff,))
            bu = g(f"{name}.up_proj.bias", (ff,))
            bdn = g(f"{name}.down_proj.bias", (d,))
            w_gu, b_gu = _pack_glu_wb(wg.t(), bg, wu.t(), bu, num_cols=11, half_pcn=7)
            self.ff.append((
                putw(w_gu), put(b_gu.reshape(1, -1), BF16),
                putw((half * wd).t()), put((half * bdn).reshape(1, -1), BF16),
            ))

        self.norms_rm = {}
        self.norm_ff1_tile = None
        for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            w_n = g(f"{n}.weight", (d,))
            if i == 0 and n == "norm_feed_forward1":
                self.norm_ff1_tile = put(w_n.reshape(1, 1, 1, d), BF16)
            else:
                self.norms_rm[n] = put(w_n.reshape(1, d), BF16, ttnn.ROW_MAJOR_LAYOUT)

        wq = to_interleaved_rows(g("self_attn.q_proj.weight", (H * hd, d)), H, hd)
        wk = to_interleaved_rows(g("self_attn.k_proj.weight", (H * hd, d)), H, hd)
        wv = g("self_attn.v_proj.weight", (H * hd, d))
        self.w_qkv = putw(torch.cat([wq, wk, wv], 0).t())
        qn_vec = to_interleaved_vec(g("self_attn.q_norm.weight", (hd,)))
        kn_vec = to_interleaved_vec(g("self_attn.k_norm.weight", (hd,)))
        self.qkn_rm = put(torch.cat([qn_vec, kn_vec], 0).reshape(1, 2 * hd), BF16, ttnn.ROW_MAJOR_LAYOUT)
        self.wo = putw(g("self_attn.o_proj.weight", (d, H * hd)).t())
        self.bo = put(g("self_attn.o_proj.bias", (d,)).reshape(1, -1), BF16)

        K = e.conv_kernel
        pw1_full_w = g("conv.pointwise_conv1.weight", (2 * d, d, 1))[:, :, 0]
        pw1_full_b = g("conv.pointwise_conv1.bias", (2 * d,))
        pw1_ba_w, pw1_ba_b = _pack_glu_wb(
            pw1_full_w[d:].t(), pw1_full_b[d:], pw1_full_w[:d].t(), pw1_full_b[:d], num_cols=8, half_pcn=3
        )
        self.pw1_ba_w = putw(pw1_ba_w)
        self.pw1_ba_b = put(pw1_ba_b.reshape(1, -1), BF16)
        dw = g("conv.depthwise_conv.weight", (d, 1, K))[:, 0, :]
        db = g("conv.depthwise_conv.bias", (d,))
        bn_w, bn_b = g("conv.norm.weight", (d,)), g("conv.norm.bias", (d,))
        bn_m, bn_v = g("conv.norm.running_mean", (d,)), g("conv.norm.running_var", (d,))
        s = bn_w / torch.sqrt(bn_v + e.bn_eps)
        dw_folded = (dw * s[:, None]).to(torch.bfloat16)
        db_folded = ((db - bn_m) * s + bn_b).to(torch.bfloat16)
        # Compact [6, 10*128] RM BF16: 1 page (2,560B) per channel group (32x less DRAM than 40 padded tiles!)
        # Layout per cg (0..5): 9 taps x 128 channels followed by 1 bias x 128 channels
        wb_rm = torch.empty((6, 10, 128), dtype=torch.bfloat16)
        for cg in range(6):
            c_lo, c_hi = cg * 128, (cg + 1) * 128
            for k in range(K):
                wb_rm[cg, k] = dw_folded[c_lo:c_hi, k]
            wb_rm[cg, 9] = db_folded[c_lo:c_hi]
        self.dw_wb_rm = put(wb_rm.reshape(6, 1280), BF16, ttnn.ROW_MAJOR_LAYOUT)

        self.pw2_w = putw(g("conv.pointwise_conv2.weight", (d, d, 1))[:, :, 0].t())
        self.pw2_b = put(g("conv.pointwise_conv2.bias", (d,)).reshape(1, -1), BF16)
        self.scale = hd ** -0.5

    def _ff(self, x, k, ctx):
        c = self.chip
        w_gu, b_gu, wd, bd = self.ff[k]
        mid_dt = BFP8 if self.bfp8_ff else BF16
        prod = c.linear(x, w_gu, b_gu, program_config=ctx["pcfg_ff_gu"], memory_config=L1, cc=self.ff_cc, dtype=mid_dt)
        ttnn.deallocate(x)
        out = c.linear(prod, wd, bd, program_config=ctx["pcfg_ff_down"], memory_config=L1, cc=self.ff_cc, dtype=BF16)
        ttnn.deallocate(prod)
        return out

    def _attn(self, x, ctx):
        c = self.chip
        e = self.cfg.enc
        B, Tp, H = ctx["B"], ctx["Tp"], e.heads
        qkv_2d = c.linear(x, self.w_qkv, program_config=ctx["pcfg_qkv"], memory_config=L1, cc=self.ff_cc, dtype=BFP8)
        ttnn.deallocate(x)
        qr, kr, v = ctx["qknorm_rope_op"](
            qkv_2d, self.qkn_rm, ctx["cos"], ctx["sin"], ctx["trans_mat"], ctx["L_valid"], B, H, Tp, e.eps, output_mem_config=L1
        )
        ttnn.deallocate(qkv_2d)
        om_2d = ttnn.transformer.scaled_dot_product_attention(
            qr, kr, v,
            attn_mask=ctx["attn_mask"],
            is_causal=False,
            scale=self.scale,
            program_config=ctx["sdpa_pcfg"],
            compute_kernel_config=self.ff_cc,
            memory_config=L1,
        )
        ttnn.deallocate(qr)
        ttnn.deallocate(kr)
        ttnn.deallocate(v)
        out = c.linear(om_2d, self.wo, self.bo, program_config=ctx["pcfg_768_lofi_in8"], memory_config=L1, cc=self.ff_cc, dtype=BF16)
        ttnn.deallocate(om_2d)
        return out

    def _conv(self, x, ctx):
        c = self.chip
        B, Tp, d = ctx["B"], ctx["Tp"], self.cfg.enc.d
        gl = c.linear(x, self.pw1_ba_w, self.pw1_ba_b, program_config=ctx["pcfg_pw1_ab"], memory_config=L1, cc=self.ff_cc, dtype=BF16)
        ttnn.deallocate(x)
        dw = self.dw1d_op(gl, self.dw_wb_rm, ctx["L_valid"], B, Tp, d, out_bfp8=False, output_mem_config=L1)
        ttnn.deallocate(gl)
        out = c.linear(dw, self.pw2_w, self.pw2_b, program_config=ctx["pcfg_768_lofi"], memory_config=L1, cc=self.ff_cc)
        ttnn.deallocate(dw)
        return out

    def forward_fused(self, x, nx, next_w_rm, write_x_last, ctx):
        """Fused Conformer block using AddRMSNormOp to combine each residual add_ + next RMSNorm."""
        op = ctx["add_rmsnorm_op"]
        eps = self.cfg.enc.eps
        nrm = self.norms_rm

        h = self._ff(nx, 0, ctx)
        nx = op(x, h, nrm["norm_self_att"], eps, write_x=True, out_bfp8=True, output_mem_config=L1)
        ttnn.deallocate(h)

        h = self._attn(nx, ctx)
        nx = op(x, h, nrm["norm_conv"], eps, write_x=True, out_bfp8=True, output_mem_config=L1)
        ttnn.deallocate(h)

        h = self._conv(nx, ctx)
        nx = op(x, h, nrm["norm_feed_forward2"], eps, write_x=True, out_bfp8=True, output_mem_config=L1)
        ttnn.deallocate(h)

        h = self._ff(nx, 1, ctx)
        nx = op(x, h, next_w_rm, eps, write_x=write_x_last, out_bfp8=write_x_last, output_mem_config=L1)
        ttnn.deallocate(h)
        return x, nx


class EncoderContextCache:
    """Caches static per-(B, Tp) RoPE tables, trans_mat, and 2D multicast matmul program configs."""

    def __init__(self, chip, cfg):
        self.chip = chip
        self.cfg = cfg
        self.trans_mat = chip.put(make_llama_trans_mat(), BF16)
        self.qknorm_rope_op = QKNormRoPEOp(chip.mesh, hd=cfg.enc.head_dim)
        self._sdpa_pcfgs = {}
        self._rope = {}
        self._pcfgs = {}
        self._add_rmsnorm_ops = {}

    def _get_add_rmsnorm_op(self, B, Tp):
        key = (B, Tp)
        if key not in self._add_rmsnorm_ops:
            self._add_rmsnorm_ops[key] = AddRMSNormOp(
                self.chip.mesh, Mt=(B * Tp) // 32, Wt=self.cfg.enc.d // 32
            )
        return self._add_rmsnorm_ops[key]

    def _get_sdpa_pcfg(self, Tp):
        if Tp not in self._sdpa_pcfgs:
            # Exact Tp/2 Q-chunk + single K-chunk (even Sk_chunk_t: 384 for 384, 448 for 416/448) -> zero online softmax rescale!
            half_tiles = -(-((Tp // 32)) // 2)
            q_chunk = half_tiles * 32
            k_chunk = ((Tp // 32 + 1) & ~1) * 32
            self._sdpa_pcfgs[Tp] = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.chip.grid,
                q_chunk_size=q_chunk,
                k_chunk_size=k_chunk,
                exp_approx_mode=True,
            )
        return self._sdpa_pcfgs[Tp]

    def _get_rope(self, Tp):
        if Tp not in self._rope:
            e = self.cfg.enc
            cos, sin = make_llama_rope_tables(Tp, e.head_dim, e.rope_theta)
            self._rope[Tp] = (
                self.chip.put(cos.reshape(1, 1, Tp, e.head_dim), BF16),
                self.chip.put(sin.reshape(1, 1, Tp, e.head_dim), BF16),
            )
        return self._rope[Tp]

    def get_pcfgs(self, B, Tp):
        key = (B, Tp)
        if key not in self._pcfgs:
            e = self.cfg.enc
            gx, gy = self.chip.grid.x, self.chip.grid.y
            Mt = (B * Tp) // 32
            dt = e.d // 32       # 24
            fft = e.ff // 32     # 72
            dc_dt = self.cfg.dec.d // 32  # 32
            sub_kt = (e.sub_channels * (e.mel_bins // (2 ** e.n_sub_convs))) // 32  # 128
            pcm = -(-Mt // gy)
            last_m = Mt - (gy - 1) * pcm
            sh2 = 2 if (pcm % 2 == 0 and last_m > 0 and last_m % 2 == 0) else 1
            pcfg_ff_down = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(8, gy),
                in0_block_w=12 if (fft % 12 == 0 and pcm <= 16) else 8,
                out_subblock_h=sh2,
                out_subblock_w=3,
                per_core_M=pcm,
                per_core_N=3,
                transpose_mcast=False,
                fused_activation=None,
            ) if dt == 24 and gy == 10 else _make_2d_mcast_cfg(Mt, fft, dt, gx, gy, fp32_acc=False, in0_bfp8=True)
            pcfg_qkv = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(gx, gy),
                in0_block_w=8 if (dt % 8 == 0 and pcm <= 16) else (6 if dt % 6 == 0 else 4),
                out_subblock_h=1,
                out_subblock_w=7,
                per_core_M=pcm,
                per_core_N=7,
                transpose_mcast=False,
                fused_activation=None,
            ) if (3 * dt == 72 and gx == 11 and gy == 10) else _make_2d_mcast_cfg(Mt, dt, 3 * dt, gx, gy, fp32_acc=False, out_bfp8=True)
            pcfg_ff_gu = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(11, gy),
                in0_block_w=6 if pcm <= 16 else 4,
                out_subblock_h=1,
                out_subblock_w=7,
                per_core_M=pcm,
                per_core_N=14,
                transpose_mcast=False,
                fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU, 2.0, float(fft)),
            )
            pcfg_pw1_ab = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(8, gy),
                in0_block_w=8 if pcm <= 16 else 6,
                out_subblock_h=sh2,
                out_subblock_w=3,
                per_core_M=pcm,
                per_core_N=6,
                transpose_mcast=False,
                fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 1.0),
            )
            pcfg_cross_kv = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(gx, gy),
                in0_block_w=8,
                out_subblock_h=1,
                out_subblock_w=6,
                per_core_M=pcm,
                per_core_N=6,
                transpose_mcast=False,
                fused_activation=None,
            ) if (2 * dc_dt == 64 and gx == 11 and gy == 10) else _make_2d_mcast_cfg(Mt, dc_dt, 2 * dc_dt, gx, gy, fp32_acc=False)
            pcfg_768_exact = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(8, gy),
                in0_block_w=8 if pcm <= 16 else 6,
                out_subblock_h=sh2,
                out_subblock_w=3,
                per_core_M=pcm,
                per_core_N=3,
                transpose_mcast=False,
                fused_activation=None,
            ) if (dt == 24 and gy == 10) else None
            self._pcfgs[key] = {
                "pcfg_sub_out":   _make_2d_mcast_cfg(Mt, sub_kt, dt, gx, gy, fp32_acc=False, cb_budget=350_000),
                "pcfg_ff_gu":     pcfg_ff_gu,
                "pcfg_ff_down":   pcfg_ff_down,
                "pcfg_pw1_ab":    pcfg_pw1_ab,
                "pcfg_qkv":       pcfg_qkv,
                "pcfg_768":       _make_2d_mcast_cfg(Mt, dt, dt, gx, gy, fp32_acc=True),
                "pcfg_768_lofi":  pcfg_768_exact or _make_2d_mcast_cfg(Mt, dt, dt, gx, gy, fp32_acc=False),
                "pcfg_768_lofi_in8": pcfg_768_exact or _make_2d_mcast_cfg(Mt, dt, dt, gx, gy, fp32_acc=False, in0_bfp8=True),
                "pcfg_bridge":    _make_2d_mcast_cfg(Mt, dt, dc_dt, gx, gy, fp32_acc=False),
                "pcfg_cross_kv":  pcfg_cross_kv,
            }
        return self._pcfgs[key]

    def make_ctx(self, B, Tp, row_mask, attn_mask, L_valid):
        cos, sin = self._get_rope(Tp)
        ctx = {
            "B": B,
            "Tp": Tp,
            "row_mask": row_mask,
            "attn_mask": attn_mask,
            "L_valid": L_valid,
            "cos": cos,
            "sin": sin,
            "trans_mat": self.trans_mat,
            "qknorm_rope_op": self.qknorm_rope_op,
            "add_rmsnorm_op": self._get_add_rmsnorm_op(B, Tp),
            "sdpa_pcfg": self._get_sdpa_pcfg(Tp),
        }
        ctx.update(self.get_pcfgs(B, Tp))
        return ctx
