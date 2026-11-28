# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""mHC for a one-token decode step with the streams packed 4 rows a token (after the Blackhole port's
``mhc_stream_read`` / ``mhc_stream_write``, which pack the streams the same way so the mixing stays in whole tiles).

Packed streams: bf16 TILE ``[1, 1, 32, D]``, row ``i < hc`` holds stream ``i`` of the step's token, rows ``hc ..`` are
zero (every op below keeps them zero). In this form the read and the write are each a couple of small matmuls against
``[32, 32]`` coefficient tiles instead of ~100 one-column slices / broadcasts over ``[32, hc * D]`` rows:

    mixes  = rsqrt(mean(x^2) + eps) * (x_flat @ fn^T)       x_flat @ fn^T = sum_i X_i @ fn_i  (block-diagonal of X @ Fcat)
    pre, post, comb = mhc_split_sinkhorn(mixes)              (rows 0 .. hc - 1 all hold the token's mixes)
    h      = A @ X                                           A[0, i] = pre_i                     -> [32, D], row 0 real
    X'     = Bc @ X + Bp @ y                                 Bc[j, i] = C[i, j], Bp[j, 0] = post_j

The matmuls run at HiFi4 with fp32 accumulation; the streams themselves are bf16 (HF carries them in the model
dtype), so the result is rounded where the composite path rounds it.
"""

from __future__ import annotations

import torch

import ttnn

from .common import DRAM, RM, TPContext, decode_mm

W = 32  # tile width


def fn_blocks(fn: torch.Tensor, hc: int, hidden: int) -> torch.Tensor:
    """HF ``hc_*_fn`` [mix, hc * D] -> [D, hc * 32]: column block ``i`` holds stream ``i``'s slice of ``fn^T``."""
    mix = fn.shape[0]
    f = fn.float().t().reshape(hc, hidden, mix)  # [hc, D, mix]
    out = torch.zeros(hc, hidden, W)
    out[:, :, :mix] = f
    return out.permute(1, 0, 2).reshape(hidden, hc * W)


class DecodeHCConsts:
    """Selection / mask tiles shared by every decode mHC of a stage."""

    def __init__(self, ctx: TPContext, hc: int, hidden: int):
        n = hc
        up = lambda x: ctx.upload(x.reshape(1, 1, *x.shape), ttnn.float32)
        diag = torch.zeros(W, n * W)  # keeps row i's block i of X @ Fcat
        for i in range(n):
            diag[i, i * W : (i + 1) * W] = 1.0
        fold = torch.cat([torch.eye(W)] * n, 0)  # [n W, W]: sums the column blocks
        rows = torch.zeros(W, W)  # every one of rows 0 .. n - 1 gets the sum of rows 0 .. n - 1
        rows[:n, :n] = 1.0
        self.diag, self.fold, self.rows = up(diag), up(fold), up(rows)
        self.rows_mean = up(rows / (n * hidden))  # same, scaled to the mean of x^2 over the hc * D values
        m_pre = torch.zeros(W, W)
        m_pre[0, :n] = 1.0
        self.m_pre = up(m_pre)
        m_comb, sel_comb = torch.zeros(W, W), torch.zeros(W, W)
        for i in range(n):
            for j in range(n):
                m_comb[j, i * n + j] = 1.0  # row j keeps C[i, j] (comb column i n + j)
                sel_comb[i * n + j, i] = 1.0  # ... and moves it to column i
        self.m_comb, self.sel_comb = up(m_comb), up(sel_comb)
        m_post, sel_post = torch.zeros(W, W), torch.zeros(W, W)
        for j in range(n):
            m_post[j, j] = 1.0
            sel_post[j, 0] = 1.0
        self.m_post, self.sel_post = up(m_post), up(sel_post)
        mean = torch.zeros(W, W)  # row 0 = mean of rows 0 .. n - 1
        mean[0, :n] = 1.0 / n
        self.mean = up(mean)
        self.ones = ctx.upload(torch.ones(1, 1, hidden, W), ttnn.bfloat16)  # row sums as a (multi-core) matmul


def decode_hc_consts(ctx: TPContext, hc: int, hidden: int) -> DecodeHCConsts:
    key = ("decode_hc", hc, hidden)
    cache = ctx.__dict__.setdefault("_consts", {})
    if key not in cache:
        cache[key] = DecodeHCConsts(ctx, hc, hidden)
    return cache[key]


def _as_tile_width(x: ttnn.Tensor) -> ttnn.Tensor:
    """[.., T, w <= 32] TILE -> [.., T, 32]: the tile's padding columns become logical (callers mask them)."""
    s = list(x.shape)
    if s[-1] == W:
        return x
    shape = ttnn.Shape(s[:-1] + [W])
    return ttnn.reshape(x, shape, shape)


class DecodeHyperConnection:
    """The decode-step form of one ``HyperConnection`` (same Sinkhorn constants), on packed streams."""

    def __init__(self, ctx: TPContext, hcon, fn_dec: ttnn.Tensor, hc: int, hidden: int):
        self.ctx = ctx
        self.hcon = hcon
        self.fn_dec = fn_dec  # bf16 [1, 1, D, hc * 32]
        self.n, self.hidden = hc, hidden
        self.k = decode_hc_consts(ctx, hc, hidden)

    def _mm(self, a, b, dtype=ttnn.float32):
        return ttnn.matmul(a, b, dtype=dtype, compute_kernel_config=self.ctx.hifi4, memory_config=DRAM)

    def _wide(self, a, b, dtype=ttnn.float32):  # [32, K] @ [K, N >= D]: the decode config
        return decode_mm(self.ctx, a, b, dtype=dtype, ckc=self.ctx.hifi4)

    def pre(self, xs: ttnn.Tensor):
        """xs packed [1, 1, 32, D] (bf16 or fp32) -> (h bf16 [1, 1, 32, D] row 0 real, Bc, Bp [1, 1, 32, 32] write
        coefficients). Every product accumulates in fp32; bf16 streams enter the matmuls exactly."""
        k, hcon = self.k, self.hcon
        blocks = ttnn.multiply(self._wide(xs, self.fn_dec), k.diag)  # [32, hc * 32]: row i keeps X_i @ fn_i
        mixes = self._mm(k.rows, self._mm(blocks, k.fold))  # rows 0 .. hc - 1: x_flat @ fn^T
        ss = self._wide(
            ttnn.multiply(xs, xs, dtype=ttnn.float32), k.ones
        )  # [32, 32]: every column the row's sum of squares
        inv = ttnn.rsqrt(ttnn.add(self._mm(k.rows_mean, ss), hcon.norm_eps))
        mixes = ttnn.multiply(mixes, inv)
        pre, post, comb = ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn(
            mixes, hcon.consts, self.n, hcon.iters, hcon.hc_eps
        )
        pre, post, comb = (_as_tile_width(ttnn.reshape(u, (1, 1, W, u.shape[-1]))) for u in (pre, post, comb))
        h = self._wide(ttnn.multiply(pre, k.m_pre), xs, dtype=ttnn.bfloat16)
        bc = self._mm(ttnn.multiply(comb, k.m_comb), k.sel_comb)
        bp = self._mm(ttnn.multiply(post, k.m_post), k.sel_post)
        return h, bc, bp

    def post(self, y: ttnn.Tensor, xs: ttnn.Tensor, bc: ttnn.Tensor, bp: ttnn.Tensor) -> ttnn.Tensor:
        """y [1, 1, 32, D] sublayer output (row 0 real), xs packed -> new packed streams bf16 TILE."""
        # bf16 y goes into the fp32 matmul as is (exact), and the add rounds straight to bf16: two typecasts fewer
        return ttnn.add(self._wide(bc, xs), self._wide(bp, y), dtype=ttnn.bfloat16)


# ---------------------------------------------------------------------------------------------------------------
# packed <-> the RM [1, 1, rows, hc * D] wire / host form (row 0 the token)
def pack_streams(ctx: TPContext, row_rm: ttnn.Tensor, hc: int, hidden: int) -> ttnn.Tensor:
    """bf16 RM [1, 1, r, hc * D] (row 0 the token) -> packed bf16 TILE [1, 1, 32, D]."""
    if row_rm.shape[-2] != 1:
        row_rm = ttnn.slice(row_rm, (0, 0, 0, 0), (1, 1, 1, hc * hidden))
    return pack_rows(ctx, ttnn.reshape(row_rm, (1, 1, hc, hidden)), hc, hidden)


def pack_rows(ctx: TPContext, rows_rm: ttnn.Tensor, hc: int, hidden: int) -> ttnn.Tensor:
    """bf16 RM [1, 1, hc, D] (stream i in row i) -> packed bf16 TILE [1, 1, 32, D]."""
    x = ttnn.concat([rows_rm, _zero_rows(ctx, W - hc, hidden)], dim=2)
    return ttnn.to_layout(x, ttnn.TILE_LAYOUT, memory_config=DRAM)


def embed_rows(ctx: TPContext, e_rm: ttnn.Tensor, hc: int, hidden: int) -> ttnn.Tensor:
    """bf16 RM [1, 1, 1, D] token embedding -> packed streams (every stream the embedding)."""
    return pack_rows(ctx, ttnn.concat([e_rm] * hc, dim=2), hc, hidden)


def _zero_rows(ctx: TPContext, rows: int, width: int) -> ttnn.Tensor:
    key = ("zero_rows", rows, width)
    cache = ctx.__dict__.setdefault("_consts", {})
    if key not in cache:
        cache[key] = ctx.upload(torch.zeros(1, 1, rows, width), ttnn.bfloat16, RM)
    return cache[key]


def unpack_streams(packed: ttnn.Tensor, hc: int, hidden: int, memory_config=DRAM) -> ttnn.Tensor:
    """packed bf16 TILE [1, 1, 32, D] -> bf16 RM [1, 1, 1, hc * D]."""
    x = ttnn.slice(packed, (0, 0, 0, 0), (1, 1, hc, hidden))
    x = ttnn.to_layout(x, RM, memory_config=memory_config)
    return ttnn.reshape(x, (1, 1, 1, hc * hidden))


def stream_mean(ctx: TPContext, packed: ttnn.Tensor, hc: int, hidden: int) -> ttnn.Tensor:
    """packed streams -> fp32 [1, 1, 32, D], row 0 the mean of the streams (the head's input)."""
    k = decode_hc_consts(ctx, hc, hidden)
    return ttnn.matmul(
        k.mean,
        ttnn.typecast(packed, ttnn.float32),
        dtype=ttnn.float32,
        compute_kernel_config=ctx.hifi4,
        memory_config=DRAM,
    )
