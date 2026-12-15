# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""FastConformer encoder of cohere_asr_v2 on the device (ttnn), float32 activations, bf16 (checkpoint) weights.

Layout: activations are [1, 1, Tp, d] TILE fp32 with Tp = round_up(T_valid, 32) encoder frames. Only the valid frames
of the subsampler output are kept (T_valid = the reference's output length); frames >= T_valid are padding: they are
zeroed at the entry of every block, never read by the depthwise convolution (its shift matrix only reads valid frames)
and masked as attention keys (additive -1e9). In the reference the frames >= T_valid are masked the same way
(attention mask on keys, conv module input zeroed), so the valid frames are the same computation.

Subsampler (Conv2d stack on [T, 128] mel): every convolution is computed from strided slices of the zero-padded
NHWC activation (row-major), each multiplied by its per-tap weight row and summed in fp32 on the device
(no ttnn.conv2d); the pointwise convolutions and the output linear are ttnn.linear. Masks after every conv as in
the reference. The flatten [C, F] -> C*F of the reference is absorbed into a permutation of the linear's columns.

Conv module depthwise Conv1d (k=9): stacked 0/1 shift matrix S [9*Tp, Tp] (exact) times the GLU output, then per-tap
per-channel scale and sum (BatchNorm folded into the taps and bias on the host, fp32).

RoPE (HF rotate_half form) without slicing a head in halves: rotate_half(q) = x @ Wq_rot with Wq_rot the per-head
signed row permutation of Wq (exact, bf16), and the q_norm weight permuted the same way.
"""
import math

import torch
import ttnn

from ct2.tt.ops import F32, BF16, round_up


def rope_tables(T, head_dim, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
    freqs = torch.arange(T, dtype=torch.float)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rot_rows(w, heads, hd):
    """Rows of a projection weight [heads*hd, in] -> rows giving rotate_half of each head's output."""
    w = w.reshape(heads, hd, -1)
    h = hd // 2
    return torch.cat([-w[:, h:], w[:, :h]], dim=1).reshape(heads * hd, -1)


def perm_half(v):
    h = v.shape[-1] // 2
    return torch.cat([v[..., h:], v[..., :h]], dim=-1)


class Subsampler:
    def __init__(self, chip, cons, cfg):
        e = cfg.enc
        self.chip, self.cfg = chip, cfg
        C, k = e.sub_channels, e.sub_kernel
        assert k == 3 and e.sub_stride == 2, "subsampler written for 3x3 stride-2 convolutions"
        p = "encoder.subsampler."
        n = e.n_sub_convs
        idx = [0]
        for i in range(n - 1):
            idx += [2 + 3 * i, 3 + 3 * i]  # depthwise, pointwise (nn.ModuleList indices, SiLU in between)
        w0 = cons(p + "layers.0.weight", (C, 1, k, k))
        b0 = cons(p + "layers.0.bias", (C,))
        self.conv0 = ([chip.put(w0[:, 0, kh, kw].reshape(1, 1, 1, C)) for kh in range(k) for kw in range(k)],
                      chip.put(b0.reshape(1, 1, 1, C)))
        self.stages = []
        for i in range(n - 1):
            dw, pw = idx[1 + 2 * i], idx[2 + 2 * i]
            wd = cons(p + f"layers.{dw}.weight", (C, 1, k, k))
            bd = cons(p + f"layers.{dw}.bias", (C,))
            wp = cons(p + f"layers.{pw}.weight", (C, C, 1, 1))
            bp = cons(p + f"layers.{pw}.bias", (C,))
            self.stages.append((
                [chip.put(wd[:, 0, kh, kw].reshape(1, 1, 1, C)) for kh in range(k) for kw in range(k)],
                chip.put(bd.reshape(1, 1, 1, C)),
                chip.put(wp[:, :, 0, 0].t(), BF16), chip.put(bp.reshape(1, C), BF16)))
        F = e.mel_bins // (2 ** n)
        lw = cons(p + "linear.weight", (e.d, C * F))  # columns c*F + f  ->  NHWC flatten f*C + c
        self.lin_w = chip.put(lw.reshape(e.d, C, F).permute(0, 2, 1).reshape(e.d, F * C).t(), BF16)
        self.lin_b = chip.put(cons(p + "linear.bias", (e.d,)).reshape(1, e.d), BF16)
        self.F = F
        self.n = n

    @staticmethod
    def out_len(n, layers):
        for _ in range(layers):
            n = (n + 2 - 3) // 2 + 1
        return n

    def _taps(self, xp, Ho, Wo, Cin):
        """xp: [1, 2*Ho+2, 2*Wo+2, Cin] row-major fp32, already zero-padded by 1 -> 9 tensors [1, 1, Ho*Wo, Cin]
        TILE: the inputs of the 3x3 stride-2 convolution's taps (kh, kw) in row-major order."""
        out = []
        for kh in range(3):
            for kw in range(3):
                t = ttnn.slice(xp, (0, kh, kw, 0), (1, kh + 2 * Ho - 1, kw + 2 * Wo - 1, Cin), (1, 2, 2, 1))
                t = ttnn.reshape(t, (1, 1, Ho * Wo, Cin))
                out.append(ttnn.to_layout(t, ttnn.TILE_LAYOUT))
        return out

    def _mask(self, L, Ho, Wo):
        m = (torch.arange(Ho) < L).float().repeat_interleave(Wo).reshape(1, 1, Ho * Wo, 1)
        return self.chip.put(m)

    def __call__(self, mel, L_mel, taps=None):
        """mel: [T, 128] host float32 (frames >= L_mel are zero). Returns ([1,1,Tp,d] device fp32, T_valid, Tp)."""
        c = self.chip
        e = self.cfg.enc
        T_valid = e.sub_len(L_mel)
        Tp = round_up(T_valid)
        Hin = Tp * (2 ** self.n)
        x = torch.zeros(Hin, e.mel_bins)
        n_copy = min(mel.shape[0], Hin)
        x[:n_copy] = mel[:n_copy]
        x[L_mel:] = 0.0  # the reference multiplies the features by their mask first
        H, W = Hin, e.mel_bins
        L = L_mel
        # conv0 (Cin = 1): the zero-padded mel is uploaded as channel 0 of 16 (64-byte row-major pages)
        xh = torch.zeros(1, H + 2, W + 2, 16)
        xh[0, 1:H + 1, 1:W + 1, 0] = x
        Ho, Wo = H // 2, W // 2
        tp = self._taps(c.put(xh, F32, ttnn.ROW_MAJOR_LAYOUT), Ho, Wo, 16)
        ws, b = self.conv0
        acc = None
        for t, w in zip(tp, ws):
            col = ttnn.slice(t, (0, 0, 0, 0), (1, 1, Ho * Wo, 1))
            y = ttnn.multiply(col, w)  # [HW,1] x [1,C] outer product, fp32
            acc = y if acc is None else ttnn.add(acc, y)
        acc = ttnn.add(acc, b)
        L = self.out_len(L, 1)
        H, W = Ho, Wo
        acc = c.silu(ttnn.multiply(acc, self._mask(L, H, W)))
        if taps is not None:
            taps["sub.conv0"] = (acc, H, W)
        C = e.sub_channels
        for si, (wd, bd, wp, bp) in enumerate(self.stages):
            xr = ttnn.reshape(ttnn.to_layout(acc, ttnn.ROW_MAJOR_LAYOUT), (1, H, W, C))
            xp = ttnn.pad(xr, padding=[(0, 0), (1, 1), (1, 1), (0, 0)], value=0.0)
            Ho, Wo = H // 2, W // 2
            tp = self._taps(xp, Ho, Wo, C)
            acc = None
            for t, w in zip(tp, wd):
                y = ttnn.multiply(t, w)
                acc = y if acc is None else ttnn.add(acc, y)
            acc = ttnn.add(acc, bd)
            L = self.out_len(L, 1)
            H, W = Ho, Wo
            m = self._mask(L, H, W)
            acc = ttnn.multiply(acc, m)
            acc = c.linear(acc, wp, bp)
            acc = c.silu(ttnn.multiply(acc, m))
            if taps is not None:
                taps[f"sub.stage{si}"] = (acc, H, W)
        assert H == Tp and L == T_valid, (H, Tp, L, T_valid)
        xr = ttnn.reshape(ttnn.to_layout(acc, ttnn.ROW_MAJOR_LAYOUT), (1, 1, H, W * C))
        xt = ttnn.to_layout(xr, ttnn.TILE_LAYOUT)
        out = c.linear(xt, self.lin_w, self.lin_b)
        return out, T_valid, Tp


class Block:
    """One conformer block on one chip."""

    def __init__(self, chip, cons, cfg, i):
        e = cfg.enc
        self.chip, self.cfg, self.i = chip, cfg, i
        d, H, hd, ff = e.d, e.heads, e.head_dim, e.ff
        p = f"encoder.layers.{i}."
        g = lambda n, s: cons(p + n, s)
        put, putb = chip.put, (lambda t: chip.put(t, BF16))
        half = e.ff_scale
        self.ff = []
        for name in ("feed_forward1", "feed_forward2"):
            wg = g(f"{name}.gate_proj.weight", (ff, d))
            wu = g(f"{name}.up_proj.weight", (ff, d))
            wd = g(f"{name}.down_proj.weight", (d, ff))
            bg = g(f"{name}.gate_proj.bias", (ff,))
            bu = g(f"{name}.up_proj.bias", (ff,))
            bdn = g(f"{name}.down_proj.bias", (d,))
            self.ff.append((putb(torch.cat([wg, wu], 0).t()), putb(torch.cat([bg, bu]).reshape(1, -1)),
                            putb((half * wd).t()), putb((half * bdn).reshape(1, -1))))
        self.norms = {n: put(g(f"{n}.weight", (d,)).reshape(1, 1, 1, d))
                      for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2")}
        wq = g("self_attn.q_proj.weight", (H * hd, d))
        wk = g("self_attn.k_proj.weight", (H * hd, d))
        wv = g("self_attn.v_proj.weight", (H * hd, d))
        self.w_qkv = putb(torch.cat([wq, rot_rows(wq, H, hd), wk, rot_rows(wk, H, hd), wv], 0).t())
        qn = g("self_attn.q_norm.weight", (hd,))
        kn = g("self_attn.k_norm.weight", (hd,))
        self.qn = (put(qn.reshape(1, 1, 1, hd)), put(perm_half(qn).reshape(1, 1, 1, hd)))
        self.kn = (put(kn.reshape(1, 1, 1, hd)), put(perm_half(kn).reshape(1, 1, 1, hd)))
        self.wo = putb(g("self_attn.o_proj.weight", (d, H * hd)).t())
        self.bo = putb(g("self_attn.o_proj.bias", (d,)).reshape(1, -1))
        K = e.conv_kernel
        self.pw1 = (putb(g("conv.pointwise_conv1.weight", (2 * d, d, 1))[:, :, 0].t()),
                    putb(g("conv.pointwise_conv1.bias", (2 * d,)).reshape(1, -1)))
        dw = g("conv.depthwise_conv.weight", (d, 1, K))[:, 0, :]
        db = g("conv.depthwise_conv.bias", (d,))
        bn_w, bn_b = g("conv.norm.weight", (d,)), g("conv.norm.bias", (d,))
        bn_m, bn_v = g("conv.norm.running_mean", (d,)), g("conv.norm.running_var", (d,))
        s = bn_w / torch.sqrt(bn_v + e.bn_eps)
        self.dw = [put((dw[:, k] * s).reshape(1, 1, 1, d)) for k in range(K)]
        self.dw_b = put(((db - bn_m) * s + bn_b).reshape(1, 1, 1, d))
        self.pw2 = (putb(g("conv.pointwise_conv2.weight", (d, d, 1))[:, :, 0].t()),
                    putb(g("conv.pointwise_conv2.bias", (d,)).reshape(1, -1)))

    def _ff(self, x, k):
        c = self.chip
        wgu, bgu, wd, bd = self.ff[k]
        ff = self.cfg.enc.ff
        gu = c.linear(x, wgu, bgu)
        gate = ttnn.slice(gu, (0, 0, 0, 0), (1, 1, gu.shape[2], ff))
        up = ttnn.slice(gu, (0, 0, 0, ff), (1, 1, gu.shape[2], 2 * ff))
        return c.linear(ttnn.multiply(c.silu(gate), up), wd, bd)

    def _attn(self, x, ctx):
        c = self.chip
        e = self.cfg.enc
        d, H, hd = e.d, e.heads, e.head_dim
        Tp = x.shape[2]
        qkv = c.linear(x, self.w_qkv)  # [q | q_rot | k | k_rot | v]
        cos, sin, key_bias = ctx["cos"], ctx["sin"], ctx["key_bias"]
        sl = lambda t, a, b: ttnn.slice(t, (0, 0, 0, a), (1, 1, Tp, b))
        outs = []
        for h in range(H):
            q = sl(qkv, h * hd, (h + 1) * hd)
            qr = sl(qkv, d + h * hd, d + (h + 1) * hd)
            k = sl(qkv, 2 * d + h * hd, 2 * d + (h + 1) * hd)
            kr = sl(qkv, 3 * d + h * hd, 3 * d + (h + 1) * hd)
            v = sl(qkv, 4 * d + h * hd, 4 * d + (h + 1) * hd)
            qe = self._norm_rope(q, qr, self.qn, cos, sin, e.eps)
            ke = self._norm_rope(k, kr, self.kn, cos, sin, e.eps)
            s = c.matmul(qe, ke, transpose_b=True)
            s = ttnn.add(ttnn.multiply(s, hd ** -0.5), key_bias)
            pr = c.softmax(s)
            outs.append(c.matmul(pr, v))
        o = ttnn.concat(outs, dim=-1)
        return c.linear(o, self.wo, self.bo)

    def _norm_rope(self, q, qr, wn, cos, sin, eps):
        c = self.chip
        hd = q.shape[-1]
        ss = ttnn.sum(ttnn.multiply(q, q), dim=-1, keepdim=True, compute_kernel_config=c.cc)
        inv = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / hd), eps))
        a = ttnn.multiply(ttnn.multiply(ttnn.multiply(q, inv), wn[0]), cos)
        b = ttnn.multiply(ttnn.multiply(ttnn.multiply(qr, inv), wn[1]), sin)
        return ttnn.add(a, b)

    def _conv(self, x, ctx):
        c = self.chip
        d = self.cfg.enc.d
        Tp = x.shape[2]
        y = c.linear(x, *self.pw1)
        a = ttnn.slice(y, (0, 0, 0, 0), (1, 1, Tp, d))
        b = ttnn.slice(y, (0, 0, 0, d), (1, 1, Tp, 2 * d))
        gl = ttnn.multiply(a, c.sigmoid(b))
        gl = ttnn.multiply(gl, ctx["row_mask"])
        xs = self._shift(gl, ctx)
        acc = self.dw_b
        for k, w in enumerate(self.dw):
            sk = ttnn.slice(xs, (0, 0, k * Tp, 0), (1, 1, (k + 1) * Tp, d))
            acc = ttnn.add(acc, ttnn.multiply(sk, w))
        return c.linear(c.silu(acc), *self.pw2)

    def _shift(self, g, ctx):
        """S [9*Tp, Tp] (0/1, bf16-exact) @ g [Tp, d]: g split into bf16 hi + fp32 lo, S exact on the FPU."""
        c = self.chip
        S = ctx["shift"]
        hi = ttnn.typecast(g, BF16)
        lo = ttnn.subtract(g, ttnn.typecast(hi, F32))
        mm = lambda a: ttnn.matmul(S, a, compute_kernel_config=c.cc, dtype=F32)
        return ttnn.add(mm(hi), mm(lo))

    def __call__(self, x, ctx, taps=None):
        c = self.chip
        e = self.cfg.enc
        n = self.norms
        x = ttnn.multiply(x, ctx["row_mask"])
        h = self._ff(c.rmsnorm(x, n["norm_feed_forward1"], e.eps), 0)
        x = ttnn.add(x, h)
        if taps is not None:
            taps["ff1"] = h
        h = self._attn(c.rmsnorm(x, n["norm_self_att"], e.eps), ctx)
        x = ttnn.add(x, h)
        if taps is not None:
            taps["attn"] = h
        h = self._conv(c.rmsnorm(x, n["norm_conv"], e.eps), ctx)
        x = ttnn.add(x, h)
        if taps is not None:
            taps["conv"] = h
        h = self._ff(c.rmsnorm(x, n["norm_feed_forward2"], e.eps), 1)
        x = ttnn.add(x, h)
        if taps is not None:
            taps["ff2"] = h
        return x


def block_context(chip, cfg, T_valid, Tp):
    """Per-length constant tensors of one chip: masks, RoPE tables, shift matrix."""
    e = cfg.enc
    valid = torch.arange(Tp) < T_valid
    key_bias = torch.where(valid, 0.0, -1e9).reshape(1, 1, 1, Tp)
    row_mask = valid.float().reshape(1, 1, Tp, 1)
    cos, sin = rope_tables(Tp, e.head_dim, e.rope_theta)
    K = e.conv_kernel
    S = torch.zeros(K, Tp, Tp)
    t = torch.arange(Tp)
    for k in range(K):
        s = t + k - K // 2
        ok = (s >= 0) & (s < T_valid) & (t < T_valid)
        S[k, t[ok], s[ok]] = 1.0
    return {"key_bias": chip.put(key_bias), "row_mask": chip.put(row_mask),
            "cos": chip.put(cos.reshape(1, 1, Tp, e.head_dim)), "sin": chip.put(sin.reshape(1, 1, Tp, e.head_dim)),
            "shift": chip.put(S.reshape(1, 1, K * Tp, Tp), BF16)}


# ========================================================================
# Fast batched encoder (bfloat16 activations, bfp8 weights, HiFi2, fused ops)
# ========================================================================

BFP8 = ttnn.bfloat8_b
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


def perm_to_llama_idx(hd):
    """Permutation mapping HF [0..hd/2-1, hd/2..hd-1] to interleaved [0, hd/2, 1, hd/2+1, ...]."""
    h = hd // 2
    idx = []
    for i in range(h):
        idx.append(i)
        idx.append(i + h)
    return torch.tensor(idx, dtype=torch.long)


def make_llama_rope_tables(T, hd, theta, mesh):
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float) / hd))
    freqs = torch.arange(T, dtype=torch.float)[:, None] * inv_freq[None, :]
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    cos = emb.cos().reshape(1, 1, T, hd).bfloat16().contiguous()
    sin = emb.sin().reshape(1, 1, T, hd).bfloat16().contiguous()
    tm = torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16)
    for i in range(0, 32, 2):
        tm[0, 0, i, i + 1] = 1.0
        tm[0, 0, i + 1, i] = -1.0
    return (
        ttnn.from_torch(cos, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=L1),
        ttnn.from_torch(sin, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=L1),
        ttnn.from_torch(tm, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=L1),
    )


def _alloc_zc_host_buf(shape, torch_dtype, tt_dtype):
    """Allocate a persistent ROW_MAJOR host ttnn.Tensor and a zero-copy torch.Tensor view of its C++ HostBuffer."""
    ht = ttnn.from_torch(torch.zeros(shape, dtype=torch_dtype), dtype=tt_dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
    sh = ht.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))
    view = torch.from_dlpack(sh).view(torch_dtype).view(shape)
    return ht, sh, view


class _EncBucket:
    """Per-(B_enc, Tp) ProgramConfigs, RoPE tables, double-buffered host/device staging buffers, and traces."""

    def __init__(self, enc, idx, B_enc, Tp, num_bufs=2):
        e = enc.e
        mesh = enc.mesh
        self.idx = idx
        self.B_enc = B_enc
        self.Tp = Tp
        self.Hin = Tp * (2 ** enc.n_sub)
        self.num_bufs = num_bufs
        Win = e.mel_bins
        hd = e.head_dim

        enc_mt = B_enc * Tp // 32
        enc_pm = -(-enc_mt // 10)
        ff_down_pn = -(-(e.d // 32) // 8)
        if enc_pm >= 13:
            ff_down_bw = 12 if (e.ff // 32) % 12 == 0 else 8
        else:
            ff_down_bw = 18 if (e.ff // 32) % 18 == 0 else (12 if (e.ff // 32) % 12 == 0 else 8)
        sh2 = 2 if (enc_pm % 2 == 0) else 1
        self.ff_down_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 10),
            in0_block_w=ff_down_bw,
            out_subblock_h=sh2 if ff_down_pn == 3 else (4 if enc_pm % 4 == 0 else sh2),
            out_subblock_w=ff_down_pn,
            per_core_M=enc_pm,
            per_core_N=ff_down_pn,
            transpose_mcast=False,
        )
        ff_gu_pn = -(-(2 * e.ff // 32) // 11)
        if enc_pm == 12:
            ff_gu_bw, ff_gu_sh, ff_gu_sw = 6, 1, 7
        elif enc_pm == 13:
            ff_gu_bw, ff_gu_sh, ff_gu_sw = 4, 1, 7
        elif enc_pm == 14:
            ff_gu_bw, ff_gu_sh, ff_gu_sw = 4, 7, 1
        else:
            ff_gu_bw, ff_gu_sh, ff_gu_sw = 4, sh2, (2 if ff_gu_pn % 2 == 0 else 1)
        self.ff_gu_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
            in0_block_w=ff_gu_bw,
            out_subblock_h=ff_gu_sh,
            out_subblock_w=ff_gu_sw,
            per_core_M=enc_pm,
            per_core_N=ff_gu_pn,
            transpose_mcast=False,
        )
        pw1_pn = -(-(2 * e.d // 32) // 10)
        self.pw1_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(10, 10),
            in0_block_w=8,
            out_subblock_h=1 if pw1_pn == 5 else sh2,
            out_subblock_w=pw1_pn if pw1_pn <= 5 else 2,
            per_core_M=enc_pm,
            per_core_N=pw1_pn,
            transpose_mcast=False,
        )
        ff_up_pn = -(-(e.ff // 32) // 9)
        self.ff_up_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(9, 10),
            in0_block_w=6,
            out_subblock_h=sh2,
            out_subblock_w=4 if ff_up_pn % 4 == 0 else 1,
            per_core_M=enc_pm,
            per_core_N=ff_up_pn,
            transpose_mcast=False,
        )
        self.ff_gate_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(9, 10),
            in0_block_w=6,
            out_subblock_h=sh2,
            out_subblock_w=4 if ff_up_pn % 4 == 0 else 1,
            per_core_M=enc_pm,
            per_core_N=ff_up_pn,
            transpose_mcast=False,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU),
        )
        self.dd_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 10),
            in0_block_w=8,
            out_subblock_h=sh2 if ff_down_pn == 3 else (4 if enc_pm % 4 == 0 else sh2),
            out_subblock_w=ff_down_pn,
            per_core_M=enc_pm,
            per_core_N=ff_down_pn,
            transpose_mcast=False,
        )
        self.dd_sig_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 10),
            in0_block_w=8,
            out_subblock_h=sh2 if ff_down_pn == 3 else (4 if enc_pm % 4 == 0 else sh2),
            out_subblock_w=ff_down_pn,
            per_core_M=-(-enc_mt // 10),
            per_core_N=ff_down_pn,
            transpose_mcast=False,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID),
        )
        qkv_pn = -(-(3 * e.d // 32) // 11)
        self.qkv_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
            in0_block_w=8 if enc_pm <= 14 else 4,
            out_subblock_h=1,
            out_subblock_w=qkv_pn,
            per_core_M=enc_pm,
            per_core_N=qkv_pn,
            transpose_mcast=False,
        )

        self.enc_cos, self.enc_sin, self.enc_tm = enc._shared_enc_rope

        mt_pw0_total = (B_enc * (self.Hin // 4) * (Win // 4)) // 32
        self.sub_pw0_bv = 8 if mt_pw0_total % 8 == 0 else 1
        mt_pw0_per_b = mt_pw0_total // self.sub_pw0_bv
        self.sub_pw0_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
            in0_block_w=8, out_subblock_h=1, out_subblock_w=4,
            per_core_M=-(-mt_pw0_per_b // 110), per_core_N=8,
            fuse_batch=(self.sub_pw0_bv == 1), mcast_in0=False,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU))
        mt_pw1 = (B_enc * Tp * enc.F) // 32
        self.sub_pw1_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
            in0_block_w=8, out_subblock_h=1, out_subblock_w=4,
            per_core_M=-(-mt_pw1 // 110), per_core_N=8,
            fuse_batch=True, mcast_in0=False,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU))
        self.p6_lm_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
            in0_block_w=16, out_subblock_h=1, out_subblock_w=5,
            per_core_M=1, per_core_N=5, fuse_batch=True, mcast_in0=True)
        _p6_lm_grid = ttnn.CoreRangeSet({
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 8)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(3, 9)),
        })
        self.p6_lm_ws = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_p6_lm_grid, (32, 160), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.sub_lin_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 10),
            in0_block_w=4 if enc_pm > 14 else 8, out_subblock_h=sh2, out_subblock_w=3,
            per_core_M=enc_pm, per_core_N=3, transpose_mcast=False)
        self.bridge_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(8, 10), in0_block_w=4 if enc_pm > 14 else 12,
            out_subblock_h=1, out_subblock_w=4, per_core_M=enc_pm, per_core_N=4, transpose_mcast=False)
        self.ckv_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(11, 10), in0_block_w=4 if enc_pm > 14 else 8,
            out_subblock_h=1, out_subblock_w=6, per_core_M=enc_pm, per_core_N=6, transpose_mcast=False)
        p6_pm = -(-B_enc // 10)
        self.p6_sqkv_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(8, 10), in0_block_w=32 if p6_pm == 1 else 16,
            out_subblock_h=1, out_subblock_w=8, per_core_M=p6_pm, per_core_N=8, transpose_mcast=False)
        self.p6_dd_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(8, 10), in0_block_w=32 if p6_pm == 1 else 16,
            out_subblock_h=p6_pm, out_subblock_w=4, per_core_M=p6_pm, per_core_N=4, transpose_mcast=False)
        self.p6_wug_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
            in0_block_w=8, out_subblock_h=4 if (B_enc % 4 == 0) else (2 if (B_enc % 2 == 0) else 1), out_subblock_w=2,
            per_core_M=B_enc, per_core_N=2, fuse_batch=True, mcast_in0=True)
        self.p6_down_pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(8, 10), in0_block_w=16,
            out_subblock_h=p6_pm, out_subblock_w=4, per_core_M=p6_pm, per_core_N=4, transpose_mcast=False)

        self._host_bufs = []
        self._host_tt = []
        self._host_shards = []
        i32 = ttnn.int32
        for _ in range(self.num_bufs):
            specs = [
                ("x", (B_enc, self.Hin, Win), torch.bfloat16, BF16),
                ("l0", (B_enc,), torch.int32, i32),
                ("l1", (B_enc,), torch.int32, i32),
                ("tv", (B_enc,), torch.int32, i32),
            ]
            hb, htt, hsh = {"cpt": None, "spt": None}, {"cpt": None, "spt": None}, {}
            for k, shp, tdt, ttdt in specs:
                ht, sh, vw = _alloc_zc_host_buf(shp, tdt, ttdt)
                hb[k] = vw
                htt[k] = ht
                hsh[k] = sh
            self._host_bufs.append(hb)
            self._host_tt.append(htt)
            self._host_shards.append(hsh)

        b0 = self._host_bufs[0]
        self._dev_bufs = [
            {
                "mel": ttnn.from_torch(b0["x"], dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM),
                "l0": ttnn.from_torch(b0["l0"], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM),
                "l1": ttnn.from_torch(b0["l1"], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM),
                "tv": ttnn.from_torch(b0["tv"], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM),
                "out_toks": ttnn.from_torch(
                    torch.zeros((1, ((B_enc + 31) // 32) * 32), dtype=torch.int32),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM),
                "cpt": None,
                "spt": None,
            }
            for _ in range(self.num_bufs)
        ]
        self.prompt_toks_dev = None
        self._prompt_toks_host = torch.zeros(B_enc, enc.prompt_pad, dtype=torch.int32)
        self._last_prompt_key = None
        self.out_toks_devs = [None] * self.num_bufs
        self.trace_ids = [None] * self.num_bufs
        self._cq0_done_ev = [None] * self.num_bufs
        self._mel_cq1_ev = [None] * self.num_bufs


class FastEncoder:
    """Traced batched FastConformer encoder with multi-bucket sequence-length traces sharing all weights:
    - Subsampler conv0 via custom fused C++ kernels (ct2_conv0_dw0 + ct2_sub_dw1 + ct2_sub_reshape_mask).
    - 24 Conformer blocks in L1 with fused ct2_add_rmsnorm, ct2_act_mul, ct2_dw_conv1d_k9_silu,
      ct2_enc_qkv_qknorm_rope, and dual-NOC 110-core ct2_enc_sdpa_concat.
    - In-trace bridge + 4-layer cross-KV fill + batched 6-token prompt prefill + first-token argmax.
    """

    def __init__(self, mesh, cons, cfg, B_enc=8, tp_max=448, w_dtype=BFP8, fidelity=ttnn.MathFidelity.LoFi,
                 buckets=None):
        self.mesh = mesh
        self.cfg = cfg
        self.e = e = cfg.enc
        self.w_dtype = w_dtype
        self.fast_act = True
        self.conv_lofi = False
        self.prompt_len = 6
        self.prompt_pad = 32
        self.grid = mesh.compute_with_storage_grid_size()
        self.cg = ttnn.CoreGrid(y=self.grid.y, x=self.grid.x)

        self.cc_lin = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=fidelity, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True)
        self.cc_lofi = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True)
        self.cc_hifi2 = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True)
        self.cc_norm = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False)

        def put_w(t, dt=None):
            dt = w_dtype if dt is None else dt
            return ttnn.from_torch(t.contiguous().float(), dtype=dt, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, memory_config=DRAM)

        def put_b(t):
            return ttnn.from_torch(t.contiguous().bfloat16(), dtype=BF16, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, memory_config=DRAM)

        def put_l1(t):
            return ttnn.from_torch(t.contiguous().bfloat16(), dtype=BF16, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, memory_config=L1)

        # ---- Subsampler (custom fused C++ kernels: ct2_conv0_dw0 + ct2_sub_dw1)
        C, k = e.sub_channels, e.sub_kernel
        n = e.n_sub_convs
        p = "encoder.subsampler."
        idx = [0]
        for i in range(n - 1):
            idx += [2 + 3 * i, 3 + 3 * i]

        Win = e.mel_bins
        w0 = cons(p + "layers.0.weight", (C, 1, k, k))
        b0 = cons(p + "layers.0.bias", (C,))
        W0_mat = torch.zeros(32, C, dtype=torch.float32)
        W0_mat[:9, :] = w0[:, 0, :, :].reshape(C, 9).float().t()
        W0_mat[9, :] = b0.float()
        self.sub0_w = put_w(W0_mat, BF16)

        S_kw0 = torch.zeros(32, 32, dtype=torch.float32)
        for r in range(1, 32):
            S_kw0[r, r - 1] = 1.0
        self.sub_s_kw0 = put_w(S_kw0, BF16)

        S_kw1 = torch.zeros(6 * 32, 32, dtype=torch.float32)
        for kw in range(3):
            for w2 in range(16):
                src = 2 * w2 + kw - 1
                if 0 <= src < 32:
                    S_kw1[kw * 32 + w2, src] = 1.0
                    S_kw1[(3 + kw) * 32 + (16 + w2), src] = 1.0
        self.sub_s_kw1 = put_w(S_kw1, BFP8)

        self.sub_stages = []
        for i in range(n - 1):
            dw, pw = idx[1 + 2 * i], idx[2 + 2 * i]
            wd_raw = cons(p + f"layers.{dw}.weight", (C, 1, k, k))[:, 0, :, :].reshape(C, 9).float()
            bd_raw = cons(p + f"layers.{dw}.bias", (C,)).float()
            wd_t = torch.zeros(9 * 32, C, dtype=torch.float32)
            for tap in range(9):
                wd_t[tap * 32 : (tap + 1) * 32, :] = wd_raw[:, tap].unsqueeze(0)
            bd_t = bd_raw.unsqueeze(0).repeat(32, 1)
            wp = put_w(cons(p + f"layers.{pw}.weight", (C, C, 1, 1))[:, :, 0, 0].t())
            bp_raw = cons(p + f"layers.{pw}.bias", (C,))
            bp = put_w(bp_raw.unsqueeze(0).repeat(32, 1), BF16)
            self.sub_stages.append((put_w(wd_t, BF16), put_w(bd_t, BF16), wp, bp))
        F = e.mel_bins // (2 ** n)
        lw = cons(p + "linear.weight", (e.d, C * F))
        self.sub_lin_w = put_w(lw.reshape(e.d, C, F).permute(0, 2, 1).reshape(e.d, F * C).t())
        self.sub_lin_b = put_b(cons(p + "linear.bias", (e.d,)).reshape(1, e.d))
        self.F = F
        self.n_sub = n
        self.Hin = tp_max * (2 ** n)

        # Shared shift matrices for custom L1 depthwise conv1d (K=9) across all 24 Conformer blocks
        P_sh = torch.zeros(16 * 32, 32, dtype=torch.float32)
        for j in range(4):
            s = j - 4
            for r in range(32):
                src = r + s
                if 0 <= src < 32:
                    P_sh[(2 * j) * 32 + r, src] = 1.0
                else:
                    P_sh[(2 * j + 1) * 32 + r, 32 + src] = 1.0
        for j in range(4):
            s = j + 1
            for r in range(32):
                src = r + s
                if 0 <= src < 32:
                    P_sh[(8 + 2 * j) * 32 + r, src] = 1.0
                else:
                    P_sh[(8 + 2 * j + 1) * 32 + r, src - 32] = 1.0
        self.blk_p_shift = put_w(P_sh, BF16)

        # ---- Encoder blocks
        d, H, hd, ff, K = e.d, e.heads, e.head_dim, e.ff, e.conv_kernel
        half = e.ff_scale
        def put_rm_dram(t):
            return ttnn.from_torch(t.contiguous().bfloat16(), dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   device=mesh, memory_config=DRAM)

        bucket_specs = sorted(buckets, key=lambda x: x[1]) if buckets else [(B_enc, tp_max)]
        max_tp = max(tp for _, tp in bucket_specs)
        _inv_f = 1.0 / (e.rope_theta ** (torch.arange(0, e.head_dim, 2, dtype=torch.float) / e.head_dim))
        _emb = torch.repeat_interleave(torch.arange(max_tp, dtype=torch.float)[:, None] * _inv_f[None, :], 2, dim=-1)
        _enc_cos_raw, _enc_sin_raw = _emb.cos(), _emb.sin()

        pi = perm_to_llama_idx(hd)
        self.blocks = []
        for i in range(e.layers):
            bp_ = f"encoder.layers.{i}."
            g = lambda nm, s: cons(bp_ + nm, s)
            blk = {}
            for nm in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
                w_n = g(f"{nm}.weight", (d,))
                if i == 0 and nm == "norm_feed_forward1":
                    blk[nm] = put_b(w_n.reshape(1, 1, 1, d))
                else:
                    blk[nm] = put_rm_dram(w_n.reshape(1, d))
            blk["ff"] = []
            for nm in ("feed_forward1", "feed_forward2"):
                wg = g(f"{nm}.gate_proj.weight", (ff, d))
                wu = g(f"{nm}.up_proj.weight", (ff, d))
                wd_ = g(f"{nm}.down_proj.weight", (d, ff))
                bg = g(f"{nm}.gate_proj.bias", (ff,))
                bu = g(f"{nm}.up_proj.bias", (ff,))
                bdn = g(f"{nm}.down_proj.bias", (d,))
                if self.fast_act:
                    blk["ff"].append((
                        put_w(torch.cat([wg, wu], 0).t()),
                        put_b(torch.cat([bg, bu]).reshape(1, -1)),
                        put_w((half * wd_).t()),
                        put_b((half * bdn).reshape(1, -1)),
                    ))
                else:
                    blk["ff"].append((
                        put_w(wg.t()),
                        put_b(bg.reshape(1, -1)),
                        put_w(wu.t()),
                        put_b(bu.reshape(1, -1)),
                        put_w((half * wd_).t()),
                        put_b((half * bdn).reshape(1, -1)),
                    ))
            wq = g("self_attn.q_proj.weight", (H * hd, d)).reshape(H, hd, d)[:, pi, :].reshape(H * hd, d)
            wk = g("self_attn.k_proj.weight", (H * hd, d)).reshape(H, hd, d)[:, pi, :].reshape(H * hd, d)
            wv = g("self_attn.v_proj.weight", (H * hd, d))
            blk["w_qkv"] = put_w(torch.cat([wq, wk, wv], 0).t())
            qn = g("self_attn.q_norm.weight", (hd,))[pi].float()
            kn = g("self_attn.k_norm.weight", (hd,))[pi].float()
            qn_s = qn * (hd ** -0.5)
            qn_s_swap = qn_s.reshape(-1, 2).flip(-1).reshape(-1)
            kn_swap = kn.reshape(-1, 2).flip(-1).reshape(-1)
            blk["qn"] = put_b(qn.reshape(1, 1, 1, hd))
            blk["qn_scaled"] = put_b(qn_s.reshape(1, 1, 1, hd))
            blk["kn"] = put_b(kn.reshape(1, 1, 1, hd))
            blk["cos_q"] = put_b((_enc_cos_raw * qn_s).reshape(1, 1, max_tp, hd))
            blk["sin_q"] = put_b((_enc_sin_raw * qn_s_swap).reshape(1, 1, max_tp, hd))
            blk["cos_k"] = put_b((_enc_cos_raw * kn).reshape(1, 1, max_tp, hd))
            blk["sin_k"] = put_b((_enc_sin_raw * kn_swap).reshape(1, 1, max_tp, hd))
            blk["wo"] = put_w(g("self_attn.o_proj.weight", (d, H * hd)).t())
            blk["bo"] = put_b(g("self_attn.o_proj.bias", (d,)).reshape(1, -1))
            pw1_w = g("conv.pointwise_conv1.weight", (2 * d, d, 1))[:, :, 0]
            pw1_b = g("conv.pointwise_conv1.bias", (2 * d,))
            if self.fast_act:
                blk["pw1_w"] = put_w(pw1_w.t())
                blk["pw1_b"] = put_b(pw1_b.reshape(1, -1))
            else:
                blk["pw1_wa"] = put_w(pw1_w[:d].t())
                blk["pw1_ba"] = put_b(pw1_b[:d].reshape(1, -1))
                blk["pw1_wb"] = put_w(pw1_w[d:].t())
                blk["pw1_bb"] = put_b(pw1_b[d:].reshape(1, -1))
            dw_ = g("conv.depthwise_conv.weight", (d, 1, K))[:, 0, :]
            db_ = g("conv.depthwise_conv.bias", (d,))
            bn_w, bn_b = g("conv.norm.weight", (d,)), g("conv.norm.bias", (d,))
            bn_m, bn_v = g("conv.norm.running_mean", (d,)), g("conv.norm.running_var", (d,))
            s = bn_w / torch.sqrt(bn_v + e.bn_eps)
            dw_folded = (dw_ * s[:, None]).float()
            db_folded = ((db_ - bn_m) * s + bn_b).float()
            dw_t = torch.zeros(K * 32, d, dtype=torch.float32)
            for tap in range(K):
                dw_t[tap * 32 : (tap + 1) * 32, :] = dw_folded[:, tap].unsqueeze(0)
            blk["dw_w"] = put_w(dw_t, BF16)
            blk["dw_b"] = put_w(db_folded.unsqueeze(0).repeat(32, 1), BF16)
            blk["pw2_w"] = put_w(g("conv.pointwise_conv2.weight", (d, d, 1))[:, :, 0].t())
            blk["pw2_b"] = put_b(g("conv.pointwise_conv2.bias", (d,)).reshape(1, -1))
            self.blocks.append(blk)

        self.out_norm = put_rm_dram(cons("encoder.out_norm.weight", (d,)).reshape(1, d))
        self._copy_h2d = ttnn.copy_host_to_device_tensor.function
        self._from_torch = ttnn.from_torch.function
        self._to_torch = ttnn.to_torch.function
        self.p_cos = self.p_sin = self.p_tm = None

        # Detect secondary hardware command queue (cq_id=1) for overlapped mel PCIe H2D
        self._use_cq1 = False
        try:
            _ev1 = ttnn.record_event(mesh, 1)
            ttnn.event_synchronize(_ev1)
            self._use_cq1 = True
        except Exception:
            self._use_cq1 = False

        self._shared_enc_rope = make_llama_rope_tables(max_tp, hd, e.rope_theta, mesh)
        num_bufs = 2 if len(bucket_specs) > 1 else 3
        self.buckets = [_EncBucket(self, i, bs, tp, num_bufs=num_bufs) for i, (bs, tp) in enumerate(bucket_specs)]
        self.default_bucket = self.buckets[-1]

        # Backwards-compatible aliases for single-bucket callers
        dbk = self.default_bucket
        self.B_enc = dbk.B_enc
        self.Tp = dbk.Tp
        self.Hin = dbk.Hin
        self.num_bufs = dbk.num_bufs
        self._host_bufs = dbk._host_bufs
        self._host_tt = dbk._host_tt
        self._host_shards = dbk._host_shards
        self._dev_bufs = dbk._dev_bufs
        self.out_toks_devs = dbk.out_toks_devs
        self.trace_ids = dbk.trace_ids
        self.out_toks_dev = None
        self.trace_id = None

    @staticmethod
    def _sub_out_len(L):
        return (L + 2 - 3) // 2 + 1

    def pick_bucket(self, max_tv):
        for bk in self.buckets:
            if max_tv <= bk.Tp:
                return bk
        return self.default_bucket

    def _init_prompt_buffers(self, dec):
        if self.p_cos is None:
            self.p_cos, self.p_sin, self.p_tm = make_llama_rope_tables(
                self.prompt_pad, dec.hd, dec.dc.rope_theta, self.mesh)
        sink_c = dec.cross_sink_slot
        sink_s = dec.self_sink_slot
        for bk in self.buckets:
            if bk.prompt_toks_dev is not None:
                continue
            for idx_b, hb in enumerate(bk._host_bufs):
                cpt_init = dec.cross_pt_all[sink_c:sink_c + 1].repeat(bk.B_enc, 1).contiguous()
                spt_init = dec.self_pt_all[sink_s:sink_s + 1].repeat(bk.B_enc, 1).contiguous()
                ht_c, sh_c, vw_c = _alloc_zc_host_buf(tuple(cpt_init.shape), torch.int32, ttnn.int32)
                vw_c.copy_(cpt_init)
                ht_s, sh_s, vw_s = _alloc_zc_host_buf(tuple(spt_init.shape), torch.int32, ttnn.int32)
                vw_s.copy_(spt_init)
                hb["cpt"] = vw_c
                hb["spt"] = vw_s
                bk._host_tt[idx_b]["cpt"] = ht_c
                bk._host_tt[idx_b]["spt"] = ht_s
                bk._host_shards[idx_b]["cpt"] = sh_c
                bk._host_shards[idx_b]["spt"] = sh_s
            for db in bk._dev_bufs:
                db["cpt"] = ttnn.from_torch(
                    bk._host_bufs[0]["cpt"], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh, memory_config=DRAM)
                db["spt"] = ttnn.from_torch(
                    bk._host_bufs[0]["spt"], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh, memory_config=DRAM)
            bk.prompt_toks_dev = ttnn.from_torch(
                torch.zeros(1, bk.B_enc * self.prompt_pad, dtype=torch.int32),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh, memory_config=DRAM)

    def _enc_body(self, dec, db=None, bk=None):
        if bk is None:
            bk = self.default_bucket
        if db is None:
            db = bk._dev_bufs[0]
        B, Tp, e = bk.B_enc, bk.Tp, self.e
        Hin, Win, C = bk.Hin, e.mel_bins, e.sub_channels
        d, H_att, hd, K = e.d, e.heads, e.head_dim, e.conv_kernel
        scale = hd ** -0.5
        ct2_exp = ttnn._ttnn.operations.experimental

        # ---- Subsampler stage 0: fused conv0 + SiLU + m0 + dw0 + pw0 + SiLU ----
        wd0, bd0, wp0, bp0 = self.sub_stages[0]
        y_pw0 = ct2_exp.ct2_conv0_dw0(
            db["mel"], self.sub0_w, wd0, bd0, self.sub_s_kw0, db["l0"], True, wp0, bp0)
        H1 = Hin // 4

        # ---- Subsampler stage 1: fused m1 + dw1 + pw1 + SiLU + fused TILE reshape/mask + sub_lin ----
        wd1, bd1, wp1, bp1 = self.sub_stages[1]
        y_pw = ct2_exp.ct2_sub_dw1(
            y_pw0, wd1, bd1, self.sub_s_kw1, db["l1"], B, H1, False, wp1, bp1)
        ttnn.deallocate(y_pw0)

        y_t = ct2_exp.ct2_sub_reshape_mask(y_pw, db["tv"], B, Tp)
        ttnn.deallocate(y_pw)
        x = ttnn.linear(y_t, self.sub_lin_w, bias=self.sub_lin_b, program_config=bk.sub_lin_pc,
                        memory_config=L1, compute_kernel_config=self.cc_lin, dtype=BF16)
        ttnn.deallocate(y_t)

        # ---- 24 Conformer blocks (fused ct2_add_rmsnorm + ct2_enc_qkv_qknorm_rope + ct2_dw_conv1d_k9_silu) ----
        cos, sin, tm = bk.enc_cos, bk.enc_sin, bk.enc_tm
        h_bf16 = ttnn.rms_norm(x, epsilon=e.eps, weight=self.blocks[0]["norm_feed_forward1"],
                               memory_config=L1, compute_kernel_config=self.cc_norm)
        h = ttnn.typecast(h_bf16, BFP8, memory_config=L1)
        ttnn.deallocate(h_bf16)
        n_blocks = len(self.blocks)
        for bi, blk in enumerate(self.blocks):
            # FF1 (fused w_gu -> L1 BFP8 + 1-tensor split ct2_act_mul mode 8)
            if self.fast_act:
                wgu, bgu, wd_, bdn = blk["ff"][0]
                gu = ttnn.linear(h, wgu, bias=bgu, program_config=bk.ff_gu_pc,
                                 memory_config=L1, compute_kernel_config=self.cc_lofi, dtype=BFP8)
                ttnn.deallocate(h)
                fm = ct2_exp.ct2_act_mul(gu, gu, 4)
                ttnn.deallocate(gu)
            else:
                wg, bg, wu, bu, wd_, bdn = blk["ff"][0]
                fg = ttnn.linear(h, wg, bias=bg, program_config=bk.ff_gate_pc,
                                 memory_config=L1, compute_kernel_config=self.cc_lofi, dtype=BFP8)
                fu = ttnn.linear(h, wu, bias=bu, program_config=bk.ff_up_pc,
                                 memory_config=L1, compute_kernel_config=self.cc_lofi, dtype=BFP8)
                ttnn.deallocate(h)
                fm = ttnn.multiply(fg, fu, memory_config=L1, dtype=BFP8)
                ttnn.deallocate(fg); ttnn.deallocate(fu)
            h_ff = ttnn.linear(fm, wd_, bias=bdn, program_config=bk.ff_down_pc,
                               memory_config=L1, compute_kernel_config=self.cc_lofi, dtype=BFP8)
            ttnn.deallocate(fm)
            h = ct2_exp.ct2_add_rmsnorm(x, h_ff, blk["norm_self_att"], e.eps, True); ttnn.deallocate(h_ff)

            # Self-Attention (fused QK split/norm/RoPE without V + dual-NOC 110-core ct2_enc_sdpa_concat!)
            qkv = ttnn.linear(h, blk["w_qkv"], program_config=bk.qkv_pc,
                              memory_config=L1, compute_kernel_config=self.cc_lin, dtype=BFP8)
            ttnn.deallocate(h)
            q, k, _dv = ct2_exp.ct2_enc_qkv_qknorm_rope(
                qkv, blk["cos_q"], blk["sin_q"], blk["cos_k"], blk["sin_k"], tm, e.eps, B, Tp, H_att, True, True)
            ttnn.deallocate(_dv)
            o = ct2_exp.ct2_enc_sdpa_concat(
                q, k, qkv, db["tv"], B, Tp, H_att, True, True, False)
            ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(qkv)
            o_proj = ttnn.linear(o, blk["wo"], bias=blk["bo"],
                                 program_config=bk.dd_pc, memory_config=L1,
                                 compute_kernel_config=self.cc_lin, dtype=BFP8)
            ttnn.deallocate(o)
            h = ct2_exp.ct2_add_rmsnorm(x, o_proj, blk["norm_conv"], e.eps, True); ttnn.deallocate(o_proj)

            # Conv module (fused pw1 -> L1 BFP8 + 1-tensor split ct2_act_mul mode 9 BFP8->BF16 + dw_conv1d)
            cc_cv = self.cc_lofi if self.conv_lofi else self.cc_lin
            if self.fast_act:
                pab = ttnn.linear(h, blk["pw1_w"], bias=blk["pw1_b"], program_config=bk.pw1_pc,
                                  memory_config=L1, compute_kernel_config=cc_cv, dtype=BFP8)
                ttnn.deallocate(h)
                glu = ct2_exp.ct2_act_mul(pab, pab, 9)
                ttnn.deallocate(pab)
                dw_out = ct2_exp.ct2_dw_conv1d_k9_silu(
                    glu, blk["dw_w"], blk["dw_b"], self.blk_p_shift, db["tv"], B, Tp, True)
                ttnn.deallocate(glu)
            else:
                pa = ttnn.linear(h, blk["pw1_wa"], bias=blk["pw1_ba"], program_config=bk.dd_pc,
                                 memory_config=L1, compute_kernel_config=cc_cv, dtype=BF16)
                pb = ttnn.linear(h, blk["pw1_wb"], bias=blk["pw1_bb"], program_config=bk.dd_sig_pc,
                                 memory_config=L1, compute_kernel_config=cc_cv, dtype=BF16)
                ttnn.deallocate(h)
                ttnn.multiply_(pa, pb); ttnn.deallocate(pb)
                dw_out = ct2_exp.ct2_dw_conv1d_k9_silu(
                    pa, blk["dw_w"], blk["dw_b"], self.blk_p_shift, db["tv"], B, Tp, True)
                ttnn.deallocate(pa)
            h_conv = ttnn.linear(dw_out, blk["pw2_w"], bias=blk["pw2_b"], program_config=bk.dd_pc,
                                 memory_config=L1, compute_kernel_config=cc_cv, dtype=BFP8)
            ttnn.deallocate(dw_out)
            h = ct2_exp.ct2_add_rmsnorm(x, h_conv, blk["norm_feed_forward2"], e.eps, True); ttnn.deallocate(h_conv)

            # FF2 (fused w_gu -> L1 BFP8 + 1-tensor split ct2_act_mul mode 8)
            if self.fast_act:
                wgu, bgu, wd_, bdn = blk["ff"][1]
                gu = ttnn.linear(h, wgu, bias=bgu, program_config=bk.ff_gu_pc,
                                 memory_config=L1, compute_kernel_config=self.cc_lofi, dtype=BFP8)
                ttnn.deallocate(h)
                fm = ct2_exp.ct2_act_mul(gu, gu, 4)
                ttnn.deallocate(gu)
            else:
                wg, bg, wu, bu, wd_, bdn = blk["ff"][1]
                fg = ttnn.linear(h, wg, bias=bg, program_config=bk.ff_gate_pc,
                                 memory_config=L1, compute_kernel_config=self.cc_lofi, dtype=BFP8)
                fu = ttnn.linear(h, wu, bias=bu, program_config=bk.ff_up_pc,
                                 memory_config=L1, compute_kernel_config=self.cc_lofi, dtype=BFP8)
                ttnn.deallocate(h)
                fm = ttnn.multiply(fg, fu, memory_config=L1, dtype=BFP8)
                ttnn.deallocate(fg); ttnn.deallocate(fu)
            h_ff = ttnn.linear(fm, wd_, bias=bdn, program_config=bk.ff_down_pc,
                               memory_config=L1, compute_kernel_config=self.cc_lofi, dtype=BFP8)
            ttnn.deallocate(fm)
            if bi + 1 < n_blocks:
                h = ct2_exp.ct2_add_rmsnorm(x, h_ff, self.blocks[bi + 1]["norm_feed_forward1"], e.eps, True)
            else:
                x_out = ct2_exp.ct2_add_rmsnorm(x, h_ff, self.out_norm, e.eps, False)
            ttnn.deallocate(h_ff)

        ttnn.deallocate(x)
        x = x_out

        # ---- Bridge + 4-layer cross-KV fill + batched 6-token prompt prefill INSIDE encoder trace ----
        S_p, S_pad = self.prompt_len, self.prompt_pad
        D, H, KV, hd_d = dec.D, dec.H, dec.KV, dec.hd
        dscale = hd_d ** -0.5
        br = ttnn.linear(x, dec.bridge, program_config=bk.bridge_pc, memory_config=L1,
                         compute_kernel_config=dec.cc_lin, dtype=BF16)
        ttnn.deallocate(x)
        px = ttnn.reshape(
            ttnn.embedding(bk.prompt_toks_dev, dec.emb, layout=ttnn.TILE_LAYOUT, memory_config=L1),
            (1, 1, B * S_pad, D))
        ph = ttnn.rms_norm(px, epsilon=dec.dc.eps, weight=dec.layers[0]["input_layernorm"],
                           memory_config=L1, compute_kernel_config=dec.cc_norm)
        n_dec_layers = len(dec.layers)

        for j, L in enumerate(dec.layers):
            # 1) Fused Cross-KV linear (w_ckv: 1024->2048 -> BF16 on 110 cores) + K RMSNorm + BFP4 paged cache fill
            ckv = ttnn.linear(br, L["c_kv"], program_config=bk.ckv_pc, memory_config=L1,
                              compute_kernel_config=dec.cc_lin, dtype=BF16)
            _dk, _dv = ct2_exp.ct2_enc_cross_kv_norm_fill(
                ckv, ckv, L["ckn"], dec.cross_k[j], dec.cross_v[j], db["cpt"],
                dec.dc.eps, B, Tp, H, True)
            ttnn.deallocate(ckv); ttnn.deallocate(_dk); ttnn.deallocate(_dv)

            # 2) Fused B*KV-core prompt self-attention (QK-norm + RoPE + BFP8 self-KV fill + causal SDPA + concat)!
            pqkv = ttnn.linear(ph, L["s_qkv"], program_config=bk.p6_sqkv_pc, memory_config=L1,
                               compute_kernel_config=dec.cc_lin, dtype=BF16)
            ttnn.deallocate(ph)
            po = ct2_exp.ct2_p6_self_sdpa_fill(
                pqkv, L["sqn"], L["skn"], self.p_cos, self.p_sin, self.p_tm,
                dec.self_k[j], dec.self_v[j], db["spt"], dec.dc.eps, dscale, B, H, KV, S_p)
            ttnn.deallocate(pqkv)
            pa = ttnn.linear(po, L["s_o"], program_config=bk.p6_dd_pc,
                             memory_config=L1, compute_kernel_config=dec.cc_lin, dtype=BFP8)
            ttnn.deallocate(po)
            ph = ct2_exp.ct2_add_rmsnorm(px, pa, L["post_attention_layernorm"], dec.dc.eps); ttnn.deallocate(pa)

            # 3) Fused B*H-core prompt cross-attention directly from BFP4 paged cross_k/cross_v (-73 MB DRAM reads!)
            pcq = ttnn.linear(ph, L["c_q"], program_config=bk.p6_dd_pc, memory_config=L1,
                              compute_kernel_config=dec.cc_lin, dtype=BF16)
            ttnn.deallocate(ph)
            pco = ct2_exp.ct2_p6_cross_sdpa(
                pcq, L["cqn_scaled"], dec.cross_k[j], dec.cross_v[j], db["cpt"], db["tv"],
                dec.dc.eps, B, H, S_p, False)
            ttnn.deallocate(pcq)
            pa = ttnn.linear(pco, L["c_o"], program_config=bk.p6_dd_pc,
                             memory_config=L1, compute_kernel_config=dec.cc_lin, dtype=BFP8)
            ttnn.deallocate(pco)
            ph = ct2_exp.ct2_add_rmsnorm(px, pa, L["final_layernorm"], dec.dc.eps); ttnn.deallocate(pa)

            # 4) Batched prompt SwiGLU MLP (tuned 1D w_ug -> BFP8 + fast ct2_act_mul mode 7 + tuned down -> BFP8)
            pug = ttnn.linear(ph, L["w_ug"], program_config=bk.p6_wug_pc, memory_config=L1,
                              compute_kernel_config=dec.cc_lin, dtype=BFP8)
            ttnn.deallocate(ph)
            pgu = ct2_exp.ct2_act_mul(pug, pug, 7); ttnn.deallocate(pug)
            pm = ttnn.linear(pgu, L["down"], program_config=bk.p6_down_pc, memory_config=L1,
                             compute_kernel_config=dec.cc_lin, dtype=BFP8)
            ttnn.deallocate(pgu)
            next_w = dec.layers[j + 1]["input_layernorm"] if j + 1 < n_dec_layers else dec.norm
            ph = ct2_exp.ct2_add_rmsnorm(px, pm, next_w, dec.dc.eps); ttnn.deallocate(pm)

        ttnn.deallocate(br); ttnn.deallocate(px)
        px_last_t = ct2_exp.ct2_gather_tile_row(ph, B, S_p - 1)
        ttnn.deallocate(ph)
        if dec.V == 16384 and B <= 32:
            plogits = ttnn.linear(px_last_t, dec.lm, program_config=bk.p6_lm_pc, memory_config=bk.p6_lm_ws,
                                  compute_kernel_config=dec.cc_lin, dtype=BF16)
        else:
            plogits = ttnn.linear(px_last_t, dec.lm, core_grid=self.cg, memory_config=L1,
                                  compute_kernel_config=dec.cc_lin, dtype=BF16)
        ttnn.deallocate(px_last_t)
        ptoks_l1 = ct2_exp.ct2_tile_argmax(plogits, B, dec.V); ttnn.deallocate(plogits)
        ttnn.copy(ptoks_l1, db["out_toks"]); ttnn.deallocate(ptoks_l1)
        return db["out_toks"]

    def warmup(self, dec):
        self._init_prompt_buffers(dec)
        for bk in self.buckets:
            self._enc_body(dec, bk._dev_bufs[0], bk=bk)

    def capture_trace(self, dec):
        self._init_prompt_buffers(dec)
        for bk in self.buckets:
            for i in range(bk.num_bufs):
                tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                bk.out_toks_devs[i] = self._enc_body(dec, bk._dev_bufs[i], bk=bk)
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                bk.trace_ids[i] = tid
        self.out_toks_dev = self.default_bucket.out_toks_devs[0]
        self.trace_id = self.default_bucket.trace_ids[0]

    def release_trace(self):
        for bk in self.buckets:
            for i in range(bk.num_bufs):
                if bk.trace_ids[i] is not None:
                    ttnn.release_trace(self.mesh, bk.trace_ids[i])
                    bk.trace_ids[i] = None
            bk._host_bufs.clear()
            bk._host_shards.clear()
            bk._host_tt.clear()
            bk._cq0_done_ev = [None] * bk.num_bufs
            bk._mel_cq1_ev = [None] * bk.num_bufs
        self.trace_id = None

    def prepare_host_batch(self, mels, L_mels, phys_slots, prompt_toks, dec, buf_idx=0, bk=None):
        """Fill host staging buffer buf_idx of bucket bk for one B_enc sub-batch."""
        if bk is None:
            bk = self.default_bucket
        hb = bk._host_bufs[buf_idx]
        B, Tp, Hin = bk.B_enc, bk.Tp, bk.Hin
        T_valids = [min(self.e.sub_len(L), Tp) for L in L_mels]
        Ls = []
        x_h = hb["x"]
        if mels is not None:
            for b, (mel, L) in enumerate(zip(mels, L_mels)):
                Lc = min(int(L), Hin)
                nc = min(mel.shape[0], Lc)
                x_h[b, :nc, :] = mel[:nc] if mel.dtype == torch.bfloat16 else mel[:nc].bfloat16()
                if nc < Hin:
                    z_end = min(Hin, nc + 2)
                    x_h[b, nc:z_end, :].zero_()
                Ls.append(Lc)
        else:
            for b, L in enumerate(L_mels):
                Lc = min(int(L), Hin)
                if Lc < Hin:
                    z_end = min(Hin, Lc + 2)
                    x_h[b, Lc:z_end, :].zero_()
                Ls.append(Lc)
        L0 = [self._sub_out_len(L) for L in Ls]
        L1_ = [self._sub_out_len(L) for L in L0]

        sink_c = dec.cross_sink_slot
        sink_s = dec.self_sink_slot
        need_prompt_upload = False
        if prompt_toks is not None:
            pkey = tuple(tuple(p) for p in prompt_toks)
            if pkey != bk._last_prompt_key:
                bk._prompt_toks_host.zero_()
                for b in range(B):
                    bk._prompt_toks_host[b, :self.prompt_len] = torch.tensor(prompt_toks[b], dtype=torch.int32)
                bk._last_prompt_key = pkey
                need_prompt_upload = True

        c_slots = []
        s_slots = []
        for b in range(B):
            hb["l0"][b] = L0[b]
            hb["l1"][b] = L1_[b]
            hb["tv"][b] = T_valids[b]
            c_slots.append(phys_slots[b] if phys_slots[b] >= 0 else sink_c)
            s_slots.append(phys_slots[b] if (prompt_toks is not None and phys_slots[b] >= 0) else sink_s)

        hb["cpt"][:] = dec.cross_pt_all[c_slots]
        hb["spt"][:] = dec.self_pt_all[s_slots]
        return T_valids, need_prompt_upload

    def upload_mel_async(self, buf_idx=0, bk=None):
        """Enqueue mel H2D DMA on secondary hardware command queue (cq_id=1) so it overlaps
        with active dec_k_trace or enc_trace execution on cq_id=0."""
        if not self._use_cq1:
            return False
        if bk is None:
            bk = self.default_bucket
        self._copy_h2d(bk._host_tt[buf_idx]["x"], bk._dev_bufs[buf_idx]["mel"], cq_id=1)
        bk._mel_cq1_ev[buf_idx] = ttnn.record_event(self.mesh, 1)
        return True

    def launch_prepared_batch(self, need_prompt_upload=False, buf_idx=0, mel_uploaded=False, bk=None):
        """Upload zero-copy staged host buffer buf_idx of bucket bk and enqueue its trace."""
        if bk is None:
            bk = self.default_bucket
        htt = bk._host_tt[buf_idx]
        db = bk._dev_bufs[buf_idx]
        copy_h2d = self._copy_h2d
        if self._use_cq1:
            if need_prompt_upload:
                copy_h2d(self._from_torch(bk._prompt_toks_host.reshape(1, -1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), bk.prompt_toks_dev, cq_id=1)
            copy_h2d(htt["cpt"], db["cpt"], cq_id=1)
            copy_h2d(htt["spt"], db["spt"], cq_id=1)
            copy_h2d(htt["l0"], db["l0"], cq_id=1)
            copy_h2d(htt["l1"], db["l1"], cq_id=1)
            copy_h2d(htt["tv"], db["tv"], cq_id=1)
            if not mel_uploaded:
                copy_h2d(htt["x"], db["mel"], cq_id=1)
            bk._mel_cq1_ev[buf_idx] = None
            ev_in = ttnn.record_event(self.mesh, 1)
            ttnn.wait_for_event(0, ev_in)
            ttnn.execute_trace(self.mesh, bk.trace_ids[buf_idx], cq_id=0, blocking=False)
            bk._cq0_done_ev[buf_idx] = ttnn.record_event(self.mesh, 0)
            return
        if need_prompt_upload:
            copy_h2d(self._from_torch(bk._prompt_toks_host.reshape(1, -1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), bk.prompt_toks_dev)
        copy_h2d(htt["cpt"], db["cpt"])
        copy_h2d(htt["spt"], db["spt"])
        copy_h2d(htt["l0"], db["l0"])
        copy_h2d(htt["l1"], db["l1"])
        copy_h2d(htt["tv"], db["tv"])
        copy_h2d(htt["x"], db["mel"])
        ttnn.execute_trace(self.mesh, bk.trace_ids[buf_idx], cq_id=0, blocking=False)

    def read_first_toks(self, buf_idx=0, bk=None):
        if bk is None:
            bk = self.default_bucket
        if self._use_cq1:
            ev = bk._cq0_done_ev[buf_idx]
            if ev is not None:
                ttnn.wait_for_event(1, ev)
                bk._cq0_done_ev[buf_idx] = None
                return self._to_torch(bk.out_toks_devs[buf_idx].cpu(blocking=True, cq_id=1)).reshape(-1)[:bk.B_enc].to(torch.int64)
        return self._to_torch(bk.out_toks_devs[buf_idx]).reshape(-1)[:bk.B_enc].to(torch.int64)

    def encode_and_prefill(self, mels, L_mels, phys_slots, prompt_toks, dec, bk=None):
        """mels: list of B_enc tensors [T_i, 128]; L_mels: list of B_enc valid frame counts;
        phys_slots: list of B_enc physical slot indices (<0 writes to sink slots);
        prompt_toks: list of B_enc 6-token prompt lists (or None to skip self-KV write & token readback).
        Returns (T_valids, first_toks_i64 or None)."""
        if bk is None:
            bk = self.default_bucket
        T_valids, need_p = self.prepare_host_batch(mels, L_mels, phys_slots, prompt_toks, dec, buf_idx=0, bk=bk)
        self.launch_prepared_batch(need_p, buf_idx=0, bk=bk)
        if prompt_toks is not None:
            return T_valids, self.read_first_toks(buf_idx=0, bk=bk)
        return T_valids, None
