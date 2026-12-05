# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kimi Delta Attention prefill, tensor parallel over heads (modeling_glm5_next.py:620-769).

Each of the ``tp`` chips owns ``64 / tp`` heads: its slice of q/k/v (+ their conv taps), of the forget gate's
``f_b`` / ``dt_bias`` / ``A_log``, of ``b_proj`` and of the output gate's ``g_b``; ``f_a`` / ``g_a`` are replicated and
``o_proj`` is row parallel (one all-reduce per sublayer).

The recurrence is a composite of chunk-parallel ttnn ops (``ttnn.experimental.kda.prepare_chunk_recurrence`` needs 33
dataflow buffers per core and cannot run on Wormhole). Per chunk of L = 32 tokens with in-chunk cumulative log decay
``G`` (per key channel), ``kb = beta * k``, ``vb = beta * v``:

    A[i, m]  = kb_i . (k_m e^{G_i - G_m})         m < i          (strictly lower)
    Tinv     = (I + A)^-1                (block doubling, 5 levels)
    W        = Tinv (kb e^G)            Uv = Tinv vb
    M        = diag(e^{G_L}) - (k e^{G_L - G})^T W            c = (k e^{G_L - G})^T Uv
    S_out    = M S_in + c                                       (chunk-to-chunk affine map)
    U        = Uv - W S_in
    Y        = (q e^G) S_in + tril(q_i . k_m e^{G_i - G_m}) U

The affine maps are composed across chunks with a Hillis-Steele scan (log2(#chunks) batched matmul rounds), so every
step is a batched matmul over (heads, chunks). ``e^{G_i - G_m}`` is factored as ``e^{G_i - r} e^{r - G_m}`` with the
anchor ``r = G_L / 2``, which bounds both factors by ``e^{-5 L / 2}`` (fp32 safe); the masked upper triangle may
overflow and is removed with ``where``. This is the same math as HF ``chunk_kimi_delta_attention`` (chunk 64).
"""

from __future__ import annotations

import os

from dataclasses import dataclass
import torch

import ttnn

from .common import (
    DRAM,
    RM,
    TPContext,
    WeightLoader,
    decode_mm,
    decode_mm_ds,
    dram_sharded_weight,
    pad_rows32,
    to_rm,
    to_tile,
)

CHUNK = 32
# The traced decode / verify steps' KDA through the fused ops ported from the Blackhole branch (KDAFusedCache /
# KDAFusedSpecCache: decode_prepare, recurrent_decode_step, decode_finish; a bf16 state updated in fp32): 0.63 ->
# 0.35 ms a layer for one token, 1.13 -> ~0.5 for a verify step. GLM_PP_KDA_FUSED_DECODE=0: the composite ttnn ops
# (fp32 state)
# glm53_flash_wh (stock tt-metal only): the fused KDA decode ops are branch-only custom C++ ops; composite ttnn decode only.
KDA_FUSED_DECODE = os.environ.get("GLM_PP_KDA_FUSED_DECODE", "0") not in ("0", "", "false")
if KDA_FUSED_DECODE:
    raise RuntimeError(
        "GLM_PP_KDA_FUSED_DECODE=1 needs the custom fused KDA decode ops, which this stock-ttnn port does not use"
    )
# prefill: carry the state chunk by chunk (0: the log-step Hillis-Steele scan)
KDA_SEQ_SCAN = os.environ.get("GLM_PP_KDA_SEQ_SCAN", "1") not in ("0", "", "false")
KDA_FUSED_ONORM = os.environ.get("GLM_PP_KDA_FUSED_ONORM", "1") not in ("0", "", "false")


@dataclass
class KDAState:
    """Per-sequence carry of one KDA layer: conv tail (last ``K - 1`` raw q/k/v rows, RM bf16 ``[1, 1, 3, 3 W]``)
    and the recurrent state (fp32 ``[h, 128, 128]``, key x value)."""

    conv: ttnn.Tensor
    state: ttnn.Tensor


@dataclass
class KDADecodeCache:
    """Traced-decode carry of one KDA layer: the conv tail as bf16 TILE ``[1, 1, 32, 3 W]`` (rows 0 .. K - 2 the
    last raw q/k/v rows, oldest first, the rest zero) and the recurrent state (fp32 ``[h, 128, 128]``)."""

    conv: ttnn.Tensor
    state: ttnn.Tensor


@dataclass
class KDAFusedCache:
    """Traced-decode carry for the fused KDA decode ops (``ttnn.experimental.kda.decode_prepare`` /
    ``recurrent_decode_step`` / ``decode_finish``, from the Blackhole port): the conv history as three fp32 rows
    ``[1, 1, 1, 3 W]`` (oldest first) and the recurrent state in bf16 ``[h, 128, 128]`` (updated in fp32, rounded to
    bf16 once a step)."""

    hist: list
    state: ttnn.Tensor


@dataclass
class KDAFusedSpecCache:
    """The fused ops' verify-step carry (their chunked form, after the Blackhole port's ``step_spec``): ``state`` (bf16)
    holds the start state of the last step and ``rows`` that step's tokens' rows; the next step first redoes the
    accepted ones (its packet's keep code), so a rejected draft never enters the state and one state is written a step.
    The conv history keeps ``saved`` checkpoint rows to read back from."""

    hist: list
    saved: ttnn.Tensor  # [1, tokens - 1, 1, 3 W] fp32
    state: ttnn.Tensor  # [h, 128, 128] bf16
    rows: ttnn.Tensor  # [1, 1, h 4 nt 32, 32] fp32 TILE


def chunk_saved_host(users: int, heads: int, tokens: int) -> torch.Tensor:
    """Saved rows that do nothing (decays 1, the rest 0: redoing them is the identity) in the layout of
    ``recurrent_decode_step``'s chunked form (the Blackhole port's ``kda.chunk_saved_host``): a unit's slot of
    ``1536 tokens + 64`` bytes in its own whole fp32 tiles, written as the tiles' faces for the tilizing."""
    nt = ((1536 * tokens + 64) // 4 + 1023) // 1024
    units = users * heads * 4
    raw = torch.zeros(units, nt * 1024)
    raw[:, 128 * tokens : 256 * tokens] = 1.0
    tiles = raw.reshape(units * nt, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(units * nt * 32, 32)
    return tiles.reshape(users, 1, heads * 4 * nt * 32, 32)


@dataclass
class KDASpecCache:
    """Speculative-verify carry of one KDA layer: two candidates of the conv tail and the recurrent state, after the
    step's first token (``a``) and after its second (``b``); the next step continues from the one its packet's
    ``sel`` names (the draft rejected / accepted)."""

    conv_a: ttnn.Tensor
    conv_b: ttnn.Tensor
    state_a: ttnn.Tensor
    state_b: ttnn.Tensor


class _Consts:
    """Masks / identities of the chunked recurrence, per number of chunks."""

    def __init__(self, ctx: TPContext, heads: int):
        self.ctx = ctx
        self.heads = heads
        self._by_n = {}
        up = lambda x: ctx.upload(x, ttnn.float32)
        self.strict = up(torch.tril(torch.ones(CHUNK, CHUNK), -1).reshape(1, 1, CHUNK, CHUNK))
        self.incl = up(torch.tril(torch.ones(CHUNK, CHUNK)).reshape(1, 1, CHUNK, CHUNK))
        self.eye = up(torch.eye(CHUNK).reshape(1, 1, CHUNK, CHUNK))
        i, m = torch.arange(CHUNK)[:, None], torch.arange(CHUNK)[None, :]
        self.levels = []
        b = 1
        while b < CHUNK:  # (i, m) in the same 2b block, i in its lower b half, m in the upper
            sel = (i // (2 * b) == m // (2 * b)) & (i // b != m // b) & (i > m)
            self.levels.append(up(sel.float().reshape(1, 1, CHUNK, CHUNK)))
            b *= 2

    def eye_k(self, n: int, dk: int) -> ttnn.Tensor:
        if n not in self._by_n:
            self._by_n[n] = self.ctx.upload(torch.eye(dk).expand(self.heads, n, dk, dk), ttnn.float32)
        return self._by_n[n]


def _mm(ctx, a, b, **kw):
    return ttnn.matmul(a, b, dtype=ttnn.float32, compute_kernel_config=ctx.hifi4, memory_config=DRAM, **kw)


def _log_scan(ctx, M, cvec, s0, h, n, d):
    """Entry states by a Hillis-Steele scan over the chunk maps (log2(n) rounds of batched matmuls)."""
    # inclusive scan over chunks: (M, c)[j] <- (M[j] M[j-s], M[j] c[j-s] + c[j])
    s = 1
    while s < n:
        m_hi = ttnn.slice(M, (0, s, 0, 0), (h, n, d, d))
        m_lo = ttnn.slice(M, (0, 0, 0, 0), (h, n - s, d, d))
        c_hi = ttnn.slice(cvec, (0, s, 0, 0), (h, n, d, d))
        c_lo = ttnn.slice(cvec, (0, 0, 0, 0), (h, n - s, d, d))
        new_m = _mm(ctx, m_hi, m_lo)
        new_c = ttnn.add(_mm(ctx, m_hi, c_lo), c_hi)
        M = ttnn.concat([ttnn.slice(M, (0, 0, 0, 0), (h, s, d, d)), new_m], dim=1)
        cvec = ttnn.concat([ttnn.slice(cvec, (0, 0, 0, 0), (h, s, d, d)), new_c], dim=1)
        s *= 2

    # chunk exit states S_j = Mcum_j s0 + ccum_j; entry states shift by one chunk
    s_exit = _mm(ctx, ttnn.reshape(M, (h, n * d, d)), s0)
    s_exit = ttnn.add(ttnn.reshape(s_exit, (h, n, d, d)), cvec)
    s_final = ttnn.reshape(ttnn.slice(s_exit, (0, n - 1, 0, 0), (h, n, d, d)), (h, d, d))
    s0_4d = ttnn.reshape(s0, (h, 1, d, d))
    s_in = s0_4d if n == 1 else ttnn.concat([s0_4d, ttnn.slice(s_exit, (0, 0, 0, 0), (h, n - 1, d, d))], dim=1)
    return s_final, s_in


def kda_core(ctx: TPContext, consts: _Consts, q, k, v, g, beta, s0):
    """q, k, v, g: fp32 ``[h, N, 32, d]`` (q, k L2-normalized, q scaled by d^-0.5); beta: fp32 ``[h, N, 32, d]``
    (the per-head input gate broadcast over the head dim); s0: fp32 ``[h, d, d]``.
    Returns (o ``[h, N, 32, d]`` fp32, final state ``[h, d, d]`` fp32)."""
    h, n, c, d = q.shape
    G = ttnn.cumsum(g, dim=2)
    G_last = ttnn.sum(g, dim=2, keepdim=True)  # [h, N, 1, d]
    ref = ttnn.multiply(G_last, 0.5)
    e_pos = ttnn.exp(ttnn.subtract(G, ref))
    e_neg = ttnn.exp(ttnn.subtract(ref, G))
    e_G = ttnn.exp(G)
    k_end = ttnn.multiply(k, ttnn.exp(ttnn.subtract(G_last, G)))
    kb = ttnn.multiply(k, beta)
    vb = ttnn.multiply(v, beta)
    k_neg = ttnn.multiply(k, e_neg)

    # strictly-lower A (rows scaled by beta) and inclusive-lower intra-chunk scores
    A = _mm(ctx, ttnn.multiply(kb, e_pos), k_neg, transpose_b=True)
    A = ttnn.where(consts.strict, A, 0.0)
    intra = _mm(ctx, ttnn.multiply(q, e_pos), k_neg, transpose_b=True)
    intra = ttnn.where(consts.incl, intra, 0.0)
    for t in (e_pos, e_neg, k_neg):
        ttnn.deallocate(t)

    # Tinv = (I + A)^-1 by block doubling: X holds the inverses of the b x b diagonal blocks, and with L_b the
    # sub-diagonal b x b blocks inside each 2b x 2b block, (D + L_b)^-1 = X - X L_b X. Every X is a block of the true
    # inverse, so nothing grows (unlike the Neumann product, whose A^8 / A^16 cancel catastrophically when |A| ~ 1).
    tinv = None
    for lvl in consts.levels:
        lb = ttnn.multiply(A, lvl)
        if tinv is None:
            tinv = ttnn.subtract(consts.eye, lb)
        else:
            tinv = ttnn.subtract(tinv, _mm(ctx, tinv, _mm(ctx, lb, tinv)))
    W = _mm(ctx, tinv, ttnn.multiply(kb, e_G))
    Uv = _mm(ctx, tinv, vb)
    qd = ttnn.multiply(q, e_G)

    # chunk affine maps S -> M S + c
    decay_col = ttnn.transpose(ttnn.exp(G_last), -2, -1)  # [h, N, d, 1]
    M = ttnn.subtract(ttnn.multiply(consts.eye_k(n, d), decay_col), _mm(ctx, k_end, W, transpose_a=True))
    cvec = _mm(ctx, k_end, Uv, transpose_a=True)

    if KDA_SEQ_SCAN:
        # chunk by chunk, S_j = M_j S_{j-1} + c_j: n small batched matmuls (the log-step scan below copies the whole
        # [h, n, d, d] maps every round)
        s_cur = ttnn.reshape(s0, (h, 1, d, d))
        entries = [s_cur]
        for j in range(n):
            mj = ttnn.slice(M, (0, j, 0, 0), (h, j + 1, d, d))
            cj = ttnn.slice(cvec, (0, j, 0, 0), (h, j + 1, d, d))
            s_cur = ttnn.add(_mm(ctx, mj, s_cur), cj)
            ttnn.deallocate(mj)
            ttnn.deallocate(cj)
            entries.append(s_cur)
        ttnn.deallocate(M)
        ttnn.deallocate(cvec)
        s_final = ttnn.reshape(entries[-1], (h, d, d))
        s_in = entries[0] if n == 1 else ttnn.concat(entries[:-1], dim=1)
        for e in entries[1:-1]:
            ttnn.deallocate(e)
    else:
        s_final, s_in = _log_scan(ctx, M, cvec, s0, h, n, d)

    U = ttnn.subtract(Uv, _mm(ctx, W, s_in))
    o = ttnn.add(_mm(ctx, qd, s_in), _mm(ctx, intra, U))
    return o, s_final


class KDAPrefill:
    """One KDA sublayer on a stage (TP over heads)."""

    def __init__(self, ctx: TPContext, cfg, src, load: WeightLoader):
        self.ctx = ctx
        tp = ctx.tp
        self.H = cfg.linear_num_heads
        self.d = cfg.linear_head_dim
        assert self.H % tp == 0
        self.h = self.H // tp  # heads per chip
        self.W = self.h * self.d  # q / k / v channels per chip
        self.K = cfg.linear_conv_kernel_dim
        self.lower = float(cfg.linear_lower_bound)
        self.eps = cfg.rms_norm_eps
        D, H, d, h, W = cfg.hidden_size, self.H, self.d, self.h, self.W
        self.b_pad = 32  # b_proj columns per chip, padded to a tile
        sa = lambda n: src[f"self_attn.{n}"]

        def by_chip(x, dim):  # [.., C, ..] -> chunks of C / tp per chip
            return x.chunk(tp, dim=dim)

        def w_qkv():
            q, k, v = (by_chip(sa(f"{p}_proj.weight").t(), 1) for p in "qkv")
            return torch.cat([torch.cat([q[i], k[i], v[i]], 1) for i in range(tp)], 1)

        def taps():
            q, k, v = (by_chip(sa(f"{p}_conv1d.weight")[:, 0, :].t().float(), 1) for p in "qkv")  # [K, 8192]
            return torch.cat([torch.cat([q[i], k[i], v[i]], 1) for i in range(tp)], 1).reshape(1, 1, self.K, -1)

        def w_low():
            fa, ga = sa("f_a_proj.weight").t(), sa("g_a_proj.weight").t()
            b = by_chip(sa("b_proj.weight").t(), 1)
            pad = torch.zeros(D, self.b_pad - h, dtype=fa.dtype)
            return torch.cat([torch.cat([fa, ga, b[i], pad], 1) for i in range(tp)], 1)

        self.w_qkv = load("w_qkv", w_qkv, dtype=ttnn.bfloat8_b, shard_dim=-1)
        self.w_qkv_ds = dram_sharded_weight(ctx, self.w_qkv)  # the decode step's copy (None: 1D config)
        self.taps = load("conv_taps", taps, dtype=ttnn.float32, shard_dim=-1)
        self.w_low = load("w_low", w_low, dtype=ttnn.bfloat16, shard_dim=-1)
        self.w_low_ds = dram_sharded_weight(ctx, self.w_low)  # 288 columns: 9 cores in 1D, every DRAM bank sharded
        self.w_fb = load("w_fb", lambda: sa("f_b_proj.weight").t(), dtype=ttnn.bfloat16, shard_dim=-1)
        self.w_gb = load("w_gb", lambda: sa("g_b_proj.weight").t(), dtype=ttnn.bfloat16, shard_dim=-1)
        self.dt_bias = load(
            "dt_bias", lambda: sa("dt_bias").float().reshape(1, 1, 1, -1), dtype=ttnn.float32, shard_dim=-1
        )
        self.decay_rate = load(
            "decay_rate",
            lambda: sa("A_log").float().exp().repeat_interleave(d).reshape(1, 1, 1, -1),
            dtype=ttnn.float32,
            shard_dim=-1,
        )
        self.o_norm = load(
            "o_norm", lambda: sa("o_norm.weight").float().repeat(h).reshape(1, 1, 1, -1), dtype=ttnn.float32
        )
        self.w_o = load("w_o", lambda: sa("o_proj.weight").t(), dtype=ttnn.bfloat8_b, shard_dim=0)
        self.w_o_ds = dram_sharded_weight(ctx, self.w_o)
        self.consts = _Consts(ctx, h)

        # decode-step forms (one token, see decode_step)
        def taps32():
            t = taps().reshape(self.K, -1)
            return torch.cat([t, torch.zeros(32 - self.K, t.shape[-1])]).reshape(1, 1, 32, -1)

        self.taps32 = load("conv_taps32", taps32, dtype=ttnn.float32, shard_dim=-1)
        self.o_norm_d = load("o_norm_d", lambda: sa("o_norm.weight").float().reshape(1, 1, 1, -1), dtype=ttnn.float32)
        shift_in = torch.zeros(32, 32)  # the new row (row 0) to row K - 1
        shift_in[self.K - 1, 0] = 1.0
        shift_out = torch.zeros(32, 32)  # rows 1 .. K - 1 up by one (the next tail)
        for r in range(self.K - 1):
            shift_out[r, r + 1] = 1.0
        self.shift_in = ctx.upload(shift_in.reshape(1, 1, 32, 32), ttnn.bfloat16)
        self._z32 = ctx.upload(torch.zeros(1, 1, 32, D), ttnn.bfloat16)
        self.shift_out = ctx.upload(shift_out.reshape(1, 1, 32, 32), ttnn.bfloat16)

    def new_state(self) -> KDAState:
        ctx = self.ctx
        conv = ttnn.from_torch(
            torch.zeros(1, 1, self.K - 1, 3 * self.W),
            dtype=ttnn.bfloat16,
            layout=RM,
            device=ctx.device,
            memory_config=DRAM,
            mesh_mapper=ctx.replicate(),
        )
        state = ctx.upload(torch.zeros(self.h, self.d, self.d), ttnn.float32)
        return KDAState(conv=conv, state=state)

    def _heads(self, x, n):
        """[1, 1, T, h d] -> [h, N, 32, d]."""
        t = x.shape[-2]
        x = ttnn.reshape(x, (1, t, self.h, self.d))
        x = ttnn.permute(x, (0, 2, 1, 3))
        return ttnn.reshape(x, (self.h, n, CHUNK, self.d))

    def _unheads(self, x, t):
        x = ttnn.reshape(x, (1, self.h, t, self.d))
        x = ttnn.permute(x, (0, 2, 1, 3))
        return ttnn.reshape(x, (1, 1, t, self.W))

    def _l2(self, x):
        ss = ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True)
        return ttnn.multiply(x, ttnn.rsqrt(ttnn.add(ss, 1e-6)))

    def forward(self, x: ttnn.Tensor, state: KDAState, n_valid: int, valid: ttnn.Tensor):
        """x: normalized sublayer input, bf16 TILE ``[1, 1, T, D]`` (T a multiple of 32, rows >= n_valid padding);
        valid: fp32 TILE ``[1, 1, T, 1]`` (1 on real rows). Returns (bf16 TILE ``[1, 1, T, D]`` replicated, new state).
        """
        ctx = self.ctx
        t = x.shape[-2]
        n = t // CHUNK
        K, W = self.K, self.W

        # q/k/v projection + depthwise causal conv (fp32, conv weight is a strict-fp32 parameter) + SiLU
        qkv = ttnn.matmul(x, self.w_qkv, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        ext = ttnn.concat([state.conv, to_rm(qkv)], dim=2)  # [1, 1, T + K - 1, 3W] RM
        ttnn.deallocate(qkv)
        acc = None
        for j in range(K):
            rows = to_tile(ttnn.slice(ext, (0, 0, j, 0), (1, 1, j + t, 3 * W)), ttnn.float32)
            tap = ttnn.slice(self.taps, (0, 0, j, 0), (1, 1, j + 1, 3 * W))
            acc = ttnn.multiply(rows, tap) if acc is None else ttnn.addcmul(acc, rows, tap)
        new_conv = ttnn.slice(ext, (0, 0, n_valid, 0), (1, 1, n_valid + K - 1, 3 * W))
        ttnn.deallocate(ext)
        qkv = ttnn.silu(acc)
        q = ttnn.slice(qkv, (0, 0, 0, 0), (1, 1, t, W))
        k = ttnn.slice(qkv, (0, 0, 0, W), (1, 1, t, 2 * W))
        v = ttnn.slice(qkv, (0, 0, 0, 2 * W), (1, 1, t, 3 * W))
        ttnn.deallocate(qkv)

        # gates: [f_a | g_a | b_local] low-rank projection
        low = ttnn.matmul(x, self.w_low, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        d = self.d
        fa = ttnn.slice(low, (0, 0, 0, 0), (1, 1, t, d))
        ga = ttnn.slice(low, (0, 0, 0, d), (1, 1, t, 2 * d))
        bl = ttnn.slice(low, (0, 0, 0, 2 * d), (1, 1, t, 2 * d + self.h))
        f = ttnn.matmul(fa, self.w_fb, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        z = ttnn.multiply(ttnn.add(ttnn.typecast(f, ttnn.float32), self.dt_bias), self.decay_rate)
        g = ttnn.multiply(ttnn.multiply(ttnn.sigmoid(z), self.lower), valid)  # padded rows: no decay
        beta = ttnn.multiply(ttnn.sigmoid(ttnn.typecast(bl, ttnn.float32)), valid)  # padded rows: no write
        beta = ttnn.repeat_interleave(beta, d, dim=3)
        gate = ttnn.matmul(ga, self.w_gb, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)

        qh = ttnn.multiply(self._l2(self._heads(q, n)), d**-0.5)
        kh = self._l2(self._heads(k, n))
        vh = self._heads(v, n)
        gh = self._heads(g, n)
        bh = self._heads(beta, n)
        o, s_new = kda_core(ctx, self.consts, qh, kh, vh, gh, bh, state.state)

        # gated RMSNorm over each head, then the row-parallel o_proj
        ss = ttnn.mean(ttnn.multiply(o, o), dim=-1, keepdim=True)
        o = ttnn.multiply(o, ttnn.rsqrt(ttnn.add(ss, self.eps)))
        o = self._unheads(o, t)
        o = ttnn.multiply(ttnn.multiply(o, self.o_norm), ttnn.sigmoid(ttnn.typecast(gate, ttnn.float32)))
        o = ttnn.typecast(o, ttnn.bfloat16)
        y = ttnn.matmul(o, self.w_o, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        y = ctx.all_reduce(y)
        return y, KDAState(conv=new_conv, state=s_new)

    # ---------------------------------------------------------------------------------------------------------
    # one-token decode: the delta rule applied once instead of the chunked recurrence (after the Blackhole port's
    # recurrent_decode_step); heads on the batch dim, the token in row 0 of each head's tile
    def decode_cache(self, state: KDAState) -> KDADecodeCache:
        ctx = self.ctx
        conv = ttnn.concat([state.conv, ctx.zeros_rm(32 - (self.K - 1), 3 * self.W)], dim=2)
        return KDADecodeCache(conv=to_tile(conv, ttnn.bfloat16), state=ttnn.clone(state.state))

    def _row0_as(self, x, shape, dtype=ttnn.float32):
        """Row 0 of a TILE [1, 1, 32, w] -> TILE of ``shape`` (its values in row-major order), zero padded."""
        r = ttnn.slice(x, (0, 0, 0, 0), (1, 1, 1, x.shape[-1]))
        return to_tile(ttnn.reshape(to_rm(r, dtype), shape), dtype)

    def decode_step(self, x: ttnn.Tensor, cache: KDADecodeCache) -> ttnn.Tensor:
        """x: normalized sublayer input, bf16 TILE ``[1, 1, 32, D]`` with the token in row 0. Updates ``cache`` in
        place -> bf16 TILE ``[1, 1, 32, D]`` replicated (row 0 real)."""
        ctx = self.ctx
        h, d, W = self.h, self.d, self.W
        mm = lambda a, b, **kw: _mm(ctx, a, b, **kw)

        # projection, then the depthwise conv over [tail rows | new row] as one masked row sum
        if self.w_qkv_ds is not None:
            qkv = decode_mm_ds(ctx, x, self.w_qkv_ds, self.w_qkv.shape[-1])
        else:
            qkv = decode_mm(ctx, x, self.w_qkv)
        mov = lambda m, t: ttnn.matmul(m, t, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        ext = ttnn.add(cache.conv, mov(self.shift_in, qkv))  # rows 0 .. K - 1: the conv window
        ttnn.deallocate(qkv)
        conv = ttnn.sum(ttnn.multiply(ttnn.typecast(ext, ttnn.float32), self.taps32), dim=-2, keepdim=True)
        ttnn.copy(mov(self.shift_out, ext), cache.conv)

        # gates (row 0)
        if self.w_low_ds is not None:
            low = decode_mm_ds(ctx, x, self.w_low_ds, self.w_low.shape[-1], dtype=ttnn.float32, ckc=ctx.hifi4)
        else:
            low = decode_mm(ctx, x, self.w_low, dtype=ttnn.float32, ckc=ctx.hifi4)  # fp32: no typecasts below
        fa = ttnn.slice(low, (0, 0, 0, 0), (1, 1, 1, d))
        ga = ttnn.slice(low, (0, 0, 0, d), (1, 1, 1, 2 * d))
        bl = ttnn.slice(low, (0, 0, 0, 2 * d), (1, 1, 1, 2 * d + h))
        f = decode_mm(ctx, fa, self.w_fb, dtype=ttnn.float32, ckc=ctx.hifi4)
        z = ttnn.multiply(ttnn.add(f, self.dt_bias), self.decay_rate)
        g = ttnn.multiply(ttnn.sigmoid(z), self.lower)  # [1, W] log decay
        # beta is one scalar per head: [1, h] -> [h, 1, 1], broadcast over the head's d values below
        beta = ttnn.reshape(ttnn.transpose(ttnn.sigmoid(bl), -2, -1), (h, 1, 1))
        gate = decode_mm(ctx, ga, self.w_gb, dtype=ttnn.float32, ckc=ctx.hifi4)

        # to heads by transposes around a tile-aligned split (d = 128 rows a head): a row [1, n d] -> its transpose
        # [n d, 1] -> [n, d, 1] (head i's vector as a column) -> transposed again, [n, 1, d]
        cols = lambda row, n: ttnn.reshape(ttnn.transpose(row, -2, -1), (n, d, 1))
        heads = ttnn.transpose(cols(ttnn.silu(conv), 3 * h), -2, -1)  # [3h, 1, d]: q | k | v
        qk = self._l2(ttnn.slice(heads, (0, 0, 0), (2 * h, 1, d)))
        q = ttnn.multiply(ttnn.slice(qk, (0, 0, 0), (h, 1, d)), d**-0.5)
        k = ttnn.slice(qk, (h, 0, 0), (2 * h, 1, d))
        v = ttnn.slice(heads, (2 * h, 0, 0), (3 * h, 1, d))
        decay = ttnn.exp(cols(g, h))  # [h, d, 1]

        # delta rule: S' = diag(decay) S;  S = S' + beta k^T (v - k S');  o = q S
        s = ttnn.multiply(cache.state, decay)
        u = ttnn.multiply(ttnn.subtract(v, mm(k, s)), beta)
        # S' + k^T u as one broadcast multiply-add of k's column by u's row, in place (exact in fp32: the outer
        # product's matmul would round k and u to the FPU's 19 bits)
        ttnn.addcmul(s, ttnn.transpose(k, -2, -1), u, value=1.0, output_tensor=cache.state)
        o = mm(q, cache.state)  # [h, 1, d]

        # gated RMSNorm over each head, then the row-parallel o_proj
        if KDA_FUSED_ONORM:
            # one RMSNorm op over each head's row (~11 vs ~54 us; its ~bf16-level error meets the bf16 cast below)
            o = ttnn.rms_norm(o, epsilon=self.eps, weight=self.o_norm_d, compute_kernel_config=ctx.hifi4)
        else:
            ss = ttnn.mean(ttnn.multiply(o, o), dim=-1, keepdim=True)
            o = ttnn.multiply(ttnn.multiply(o, ttnn.rsqrt(ttnn.add(ss, self.eps))), self.o_norm_d)
        o = ttnn.transpose(ttnn.reshape(ttnn.transpose(o, -2, -1), (1, 1, W, 1)), -2, -1)  # [h, 1, d] -> [1, 1, 1, W]
        o = ttnn.multiply(o, ttnn.sigmoid(gate), dtype=ttnn.bfloat16)  # [1, 1, 1, W]
        y = (
            decode_mm_ds(ctx, o, self.w_o_ds, self.w_o.shape[-1])
            if self.w_o_ds is not None
            else decode_mm(ctx, o, self.w_o)
        )
        y = ctx.all_reduce(y)  # [1, 1, 1, D]
        return ttnn.add(y, self._z32)  # [1, 1, 32, D]: every row the token's (the mHC write reads row 0)

    # ---------------------------------------------------------------------------------------------------------
    # speculative verify: two tokens at consecutive positions (rows 0, 1), the delta rule applied to each in turn;
    # the state / conv tail after each token is kept as a candidate (KDASpecCache)
    def spec_cache(self, state: KDAState) -> KDASpecCache:
        ctx, K = self.ctx, self.K
        c = self.decode_cache(state)
        if not hasattr(self, "taps32_v"):
            t = ctx.download_sharded(self.taps32, dim=-1).float().reshape(1, 1, 32, -1)  # taps at rows 0 .. K - 1
            self.taps32_v = [ttnn.from_torch(
                torch.roll(t, shifts=s, dims=2), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=ctx.device,
                memory_config=DRAM, mesh_mapper=ctx.shard(-1),
            ) for s in range(2)]  # fmt: skip
            shift_in2 = torch.zeros(32, 32)  # token t (row t) -> row K - 1 + t
            shift_out = [torch.zeros(32, 32) for _ in range(2)]  # the tail after token t: rows t + 1 .. t + K - 1
            for t in range(2):
                shift_in2[K - 1 + t, t] = 1.0
                for r in range(K - 1):
                    shift_out[t][r, r + t + 1] = 1.0
            up = lambda m: ctx.upload(m.reshape(1, 1, 32, 32), ttnn.bfloat16)
            self.shift_in2 = up(shift_in2)
            self.shift_out_v = [up(m) for m in shift_out]
        return KDASpecCache(conv_a=c.conv, conv_b=ttnn.clone(c.conv), state_a=c.state, state_b=ttnn.clone(c.state))

    def decode_verify(self, x: ttnn.Tensor, cache: KDASpecCache, info) -> ttnn.Tensor:
        """x: normalized sublayer input bf16 TILE [1, 1, 32, D], rows 0, 1 the step's two tokens. Continues from the
        candidate ``info.sel`` picks, leaves the new candidates in ``cache`` -> bf16 TILE [1, 1, 32, D] (rows 0, 1)."""
        assert info.n == 2
        ctx = self.ctx
        h, d, W = self.h, self.d, self.W
        mm = lambda a, b, **kw: _mm(ctx, a, b, **kw)
        mov = lambda m, t: ttnn.matmul(m, t, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi4, memory_config=DRAM)
        bf = ttnn.bfloat16

        # the accepted candidate (exact: one of the two terms is zero)
        conv0 = ttnn.add(
            ttnn.multiply(cache.conv_a, info.unsel, dtype=bf), ttnn.multiply(cache.conv_b, info.sel, dtype=bf), dtype=bf
        )
        state0 = ttnn.addcmul(ttnn.multiply(cache.state_a, info.unsel3), cache.state_b, info.sel3)

        qkv = (
            decode_mm_ds(ctx, x, self.w_qkv_ds, self.w_qkv.shape[-1])
            if self.w_qkv_ds is not None
            else decode_mm(ctx, x, self.w_qkv)
        )
        ext = ttnn.add(conv0, mov(self.shift_in2, qkv))  # rows 0 .. K: the tail, then the two tokens
        extf = ttnn.typecast(ext, ttnn.float32)
        convs = [ttnn.sum(ttnn.multiply(extf, self.taps32_v[t]), dim=-2, keepdim=True) for t in range(2)]
        ttnn.copy(mov(self.shift_out_v[0], ext), cache.conv_a)
        ttnn.copy(mov(self.shift_out_v[1], ext), cache.conv_b)

        if self.w_low_ds is not None:
            low = decode_mm_ds(ctx, x, self.w_low_ds, self.w_low.shape[-1], dtype=ttnn.float32, ckc=ctx.hifi4)
        else:
            low = decode_mm(ctx, x, self.w_low, dtype=ttnn.float32, ckc=ctx.hifi4)
        R = low.shape[-2]
        fa = ttnn.slice(low, (0, 0, 0, 0), (1, 1, R, d))
        ga = ttnn.slice(low, (0, 0, 0, d), (1, 1, R, 2 * d))
        bl = ttnn.sigmoid(ttnn.slice(low, (0, 0, 0, 2 * d), (1, 1, R, 2 * d + h)))
        f = decode_mm(ctx, fa, self.w_fb, dtype=ttnn.float32, ckc=ctx.hifi4)
        g_all = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(ttnn.add(f, self.dt_bias), self.decay_rate)), self.lower)
        gate = decode_mm(ctx, ga, self.w_gb, dtype=ttnn.float32, ckc=ctx.hifi4)  # [32, W] rows 0, 1
        row = lambda a, t: ttnn.slice(a, (0, 0, t, 0), (1, 1, t + 1, a.shape[-1]))
        cols = lambda r, n: ttnn.reshape(ttnn.transpose(r, -2, -1), (n, d, 1))

        outs = []
        s_in = state0
        for t, s_out in enumerate((cache.state_a, cache.state_b)):
            beta = ttnn.reshape(ttnn.transpose(row(bl, t), -2, -1), (h, 1, 1))
            heads = ttnn.transpose(cols(ttnn.silu(convs[t]), 3 * h), -2, -1)  # [3h, 1, d]
            qk = self._l2(ttnn.slice(heads, (0, 0, 0), (2 * h, 1, d)))
            q = ttnn.multiply(ttnn.slice(qk, (0, 0, 0), (h, 1, d)), d**-0.5)
            k = ttnn.slice(qk, (h, 0, 0), (2 * h, 1, d))
            v = ttnn.slice(heads, (2 * h, 0, 0), (3 * h, 1, d))
            decay = ttnn.exp(cols(row(g_all, t), h))  # [h, d, 1]
            s = ttnn.multiply(s_in, decay)
            u = ttnn.multiply(ttnn.subtract(v, mm(k, s)), beta)
            ttnn.addcmul(s, ttnn.transpose(k, -2, -1), u, value=1.0, output_tensor=s_out)
            o = mm(q, s_out)  # [h, 1, d]
            if KDA_FUSED_ONORM:
                o = ttnn.rms_norm(o, epsilon=self.eps, weight=self.o_norm_d, compute_kernel_config=ctx.hifi4)
            else:
                ss = ttnn.mean(ttnn.multiply(o, o), dim=-1, keepdim=True)
                o = ttnn.multiply(ttnn.multiply(o, ttnn.rsqrt(ttnn.add(ss, self.eps))), self.o_norm_d)
            outs.append(ttnn.transpose(ttnn.reshape(ttnn.transpose(o, -2, -1), (1, 1, W, 1)), -2, -1))  # [1, 1, 1, W]
            s_in = s_out
        o = ttnn.multiply(info.rows32(outs), ttnn.sigmoid(gate), dtype=ttnn.bfloat16)  # [32, W], rows 0, 1
        y = (
            decode_mm_ds(ctx, o, self.w_o_ds, self.w_o.shape[-1])
            if self.w_o_ds is not None
            else decode_mm(ctx, o, self.w_o)
        )
        return ctx.all_reduce(y)  # [1, 1, 32, D]

    # ---------------------------------------------------------------------------------------------------------
    # one-token decode through the fused KDA ops: x projection -> decode_prepare (conv, SiLU, L2 norms, decay, beta,
    # history shift) -> recurrent_decode_step (the delta rule, the state read and written once) -> decode_finish
    # (gated RMS norm in o_proj's layout) -> o_proj
    def _fused_weights(self) -> None:
        if hasattr(self, "w_low_f"):
            return
        ctx, d, W = self.ctx, self.d, self.W
        bf = ttnn.bfloat16
        cols = lambda t, a, b: ttnn.slice(t, (0, 0, 0, a), (1, 1, t.shape[-2], b))
        wl = ttnn.reshape(self.w_low, (1, 1, self.w_low.shape[-2], self.w_low.shape[-1]))
        # [b (16, padded to 32) | f_a | g_a]: proj's tail after q | k | v (the op's beta columns first)
        self.w_low_f = ttnn.concat([cols(wl, 2 * d, 2 * d + self.b_pad), cols(wl, 0, 2 * d)], dim=-1)
        self.w_low_f_ds = dram_sharded_weight(ctx, self.w_low_f)
        fb = ttnn.reshape(self.w_fb, (1, 1, self.w_fb.shape[-2], self.w_fb.shape[-1]))
        gb = ttnn.reshape(self.w_gb, (1, 1, self.w_gb.shape[-2], self.w_gb.shape[-1]))
        z = ttnn.zeros_like(fb)
        # block diagonal [[f_b, 0], [0, g_b]]: [f_a | g_a] -> [f | gate] in one matmul
        self.w_fg = ttnn.concat([ttnn.concat([fb, z], dim=-1), ttnn.concat([z, gb], dim=-1)], dim=-2)
        self.gate_rows = ttnn.concat([self.dt_bias, self.decay_rate], dim=2)  # [1, 1, 2, W]: dt_bias, rate
        self.taps_rows = ttnn.reshape(self.taps, (1, 1, self.K, 3 * W))

    def decode_cache_fused(self, state: KDAState) -> KDAFusedCache:
        self._fused_weights()
        conv = to_tile(state.conv, ttnn.float32)  # [1, 1, K - 1, 3 W] bf16 values -> fp32 (exact)
        hist = [ttnn.slice(conv, (0, 0, r, 0), (1, 1, r + 1, 3 * self.W)) for r in range(self.K - 1)]
        hist = [ttnn.clone(h) for h in hist]
        return KDAFusedCache(hist=hist, state=ttnn.typecast(state.state, ttnn.bfloat16))

    def _fused_proj(self, x):
        """x [1, 1, 32, D] (rows 0 .. n - 1 the tokens) -> proj [1, 1, 32, 3 W + 32 + 256] bf16, fg [1, 1, 32, 2 W]."""
        ctx = self.ctx
        qkv = (
            decode_mm_ds(ctx, x, self.w_qkv_ds, self.w_qkv.shape[-1])
            if self.w_qkv_ds is not None
            else decode_mm(ctx, x, self.w_qkv)
        )
        n_low = self.w_low_f.shape[-1]
        low = (
            decode_mm_ds(ctx, x, self.w_low_f_ds, n_low, ckc=ctx.hifi4)
            if self.w_low_f_ds is not None
            else decode_mm(ctx, x, self.w_low_f, ckc=ctx.hifi4)
        )
        fga = ttnn.slice(low, (0, 0, 0, self.b_pad), (1, 1, low.shape[-2], n_low))
        fg = decode_mm(ctx, fga, self.w_fg, ckc=ctx.hifi4)
        return ttnn.concat([qkv, low], dim=-1), fg

    def _fused_out(self, o, fg, rows: int):
        ctx = self.ctx
        flat = ttnn.experimental.kda.decode_finish(o, fg, self.o_norm_d, self.h, self.eps)  # [1, 1, rows, W] bf16
        y = (
            decode_mm_ds(ctx, flat, self.w_o_ds, self.w_o.shape[-1])
            if self.w_o_ds is not None
            else decode_mm(ctx, flat, self.w_o)
        )
        return ctx.all_reduce(y)

    def decode_step_fused(self, x: ttnn.Tensor, cache: KDAFusedCache) -> ttnn.Tensor:
        """``decode_step`` through the fused ops (row 0 of x the token) -> bf16 TILE [1, 1, 32, D]."""
        proj, fg = self._fused_proj(x)
        q, k, v, e, beta = ttnn.experimental.kda.decode_prepare(
            proj, fg, *cache.hist, self.taps_rows, self.gate_rows, self.h, self.lower, self.d**-0.5, users=1
        )
        o = ttnn.experimental.kda.recurrent_decode_step(cache.state, q, k, v, e, beta)
        y = self._fused_out(o, ttnn.slice(fg, (0, 0, 0, 0), (1, 1, 1, fg.shape[-1])), 1)
        return ttnn.add(y, self._z32)  # [1, 1, 32, D]: every row the token's

    def spec_cache_fused(self, state: KDAState, n: int = 2) -> KDAFusedSpecCache:
        c = self.decode_cache_fused(state)
        ctx = self.ctx
        saved = ctx.upload(torch.zeros(1, n - 1, 1, 3 * self.W), ttnn.float32)
        rows = ctx.upload(chunk_saved_host(1, self.h, n), ttnn.float32)
        return KDAFusedSpecCache(hist=c.hist, saved=saved, state=c.state, rows=rows)

    def decode_verify_fused(self, x: ttnn.Tensor, cache: KDAFusedSpecCache, info) -> ttnn.Tensor:
        """``decode_verify`` through the fused ops' chunked form: the last step's accepted tokens (``info.keep``) are
        redone from its start state, then this step's ``n`` tokens (rows 0 .. n - 1 of x) -> bf16 TILE [1, 1, 32, D]."""
        n = info.n
        proj, fg = self._fused_proj(x)
        q, k, v, e, beta = ttnn.experimental.kda.decode_prepare(
            proj, fg, *cache.hist, self.taps_rows, self.gate_rows, self.h, self.lower, self.d**-0.5,
            users=1, keep=info.keep, saved=cache.saved, tokens=n, pair_major=True,
        )  # fmt: skip
        o = ttnn.experimental.kda.recurrent_decode_step(
            cache.state, q, k, v, e, beta, keep=info.keep, heads=self.h, tokens=n, pair_major=True, saved=cache.rows
        )
        y = self._fused_out(o, ttnn.slice(fg, (0, 0, 0, 0), (1, 1, n, fg.shape[-1])), n)
        return pad_rows32(y)
