# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""mHC for prefill chunks on token-packed streams (the same math as ``hyperconnection.HyperConnection``).

The residual streams travel as bf16 TILE ``[1, 1, hc * T, D]``: token t's streams are rows hc t .. hc t + hc - 1,
which is the memory order of the RM ``[1, 1, T, hc * D]`` streams the stages exchange, so packing / unpacking is a
reshape plus one (un)tilize per stage, not per sublayer. With hc = 4, every 32-row tile holds 8 tokens and every 128
rows 32 tokens, so the per-token stream mixes become block-diagonal batched matmuls:

    h        = A  X     A  [T / 32, 32, 128]: A[t, 4 r + i] = pre[t, i] [r == t mod 32]
    X'       = B  X     B  [T / 8, 32, 32]:   B[4 r + j, 4 r' + i] = C_t[i, j] [r == r'] (t = 8 b + r)
             + P  y     P  [T / 32, 128, 32]: P[4 r + j, r'] = post[t, j] [r == r']

and the projection ``x @ fn^T`` is ``X @ [fn_0 | fn_1 | fn_2 | fn_3]`` (row hc t + i keeps its own block i) folded
over each token's hc rows. The per-token coefficients go into the matmuls as fp32 (tf32 in the matrix engine, as the
decode form ``decode_mhc.py`` uses them); the streams, ``fn`` and the sum of squares stay exact.
"""

from __future__ import annotations

import os

import torch

import ttnn

from .common import DRAM, RM, TPContext

PACKED_MHC = os.environ.get("GLM_PP_PACKED_MHC", "1") not in ("0", "", "false")
_BLK = 32  # projection block width (24 used) and the tile


def fn_packed(fn: torch.Tensor, n: int, hidden: int) -> torch.Tensor:
    """fn [(2 + n) n, n D] -> [D, n * 32]: block i (columns 32 i .. 32 i + 24) = fn[:, i D : (i + 1) D]^T."""
    m = fn.shape[0]
    out = torch.zeros(hidden, n * _BLK, dtype=fn.dtype)
    for i in range(n):
        out[:, i * _BLK : i * _BLK + m] = fn[:, i * hidden : (i + 1) * hidden].t()
    return out


class _Masks:
    """Shape-only constants (per stage, shared by every layer)."""

    def __init__(self, ctx: TPContext, n: int):
        assert n == 4, "packed mHC assumes 4 streams (8 tokens a tile row)"
        up = lambda x: ctx.upload(x.reshape(1, 1, *x.shape), ttnn.float32)
        r = torch.arange(32)[:, None]
        c = torch.arange(32)[None, :]
        # projection: row r of a tile keeps column block r mod 4
        self.proj = up(torch.cat([(r % n == i).float().expand(32, _BLK) for i in range(n)], 1))  # [32, 128]
        self.e_ss = up((torch.arange(32) == 24).float().reshape(1, 32))  # the sum of squares goes to column 24
        cc = torch.arange(128)[None, :]
        self.a = up((cc // n == r).float())  # [32, 128]
        self.b = up((c // n == r // n).float())  # [32, 32]
        rr = torch.arange(128)[:, None]
        self.p = up((c == rr // n).float())  # [128, 32]


_MASKS = {}


def masks(ctx: TPContext, n: int) -> _Masks:
    key = id(ctx)
    if key not in _MASKS:
        _MASKS[key] = _Masks(ctx, n)
    return _MASKS[key]


def pack_streams(ctx: TPContext, streams_rm: ttnn.Tensor, n: int) -> ttnn.Tensor:
    """bf16 RM [1, 1, T, n D] -> bf16 TILE [1, 1, n T, D]."""
    t, w = streams_rm.shape[-2], streams_rm.shape[-1]
    x = ttnn.reshape(streams_rm, (1, 1, n * t, w // n))
    return ttnn.to_layout(x, ttnn.TILE_LAYOUT, memory_config=DRAM)


def unpack_streams(ctx: TPContext, packed: ttnn.Tensor, n: int) -> ttnn.Tensor:
    """bf16 TILE [1, 1, n T, D] -> bf16 RM [1, 1, T, n D]."""
    rows, d = packed.shape[-2], packed.shape[-1]
    x = ttnn.to_layout(packed, RM, memory_config=DRAM)
    return ttnn.reshape(x, (1, 1, rows // n, n * d))


class PackedHyperConnection:
    def __init__(self, ctx: TPContext, hcon, fn_p: ttnn.Tensor, n: int, hidden: int):
        self.ctx = ctx
        self.hcon = hcon  # Sinkhorn constants, eps
        self.fn_p = fn_p  # bf16 [D, n * 32]
        self.n, self.hidden = n, hidden
        self.m = masks(ctx, n)
        self.ckc = ctx.hifi4

    def _mm(self, a, b, dtype=ttnn.float32, rows_per_core: bool = False):
        pc = None
        if rows_per_core:  # batched [*, 32, 32] @ [*, 32, D]: one tile row a block (the default config: 1.75x slower)
            pc = ttnn.MatmulMultiCoreReuseProgramConfig(
                compute_with_storage_grid_size=self.ctx.device.compute_with_storage_grid_size(),
                in0_block_w=1,
                out_subblock_h=1,
                out_subblock_w=4,
                per_core_M=1,
                per_core_N=b.shape[-1] // 32,
            )
        return ttnn.matmul(a, b, dtype=dtype, compute_kernel_config=self.ckc, memory_config=DRAM, program_config=pc)

    def pre(self, xp: ttnn.Tensor):
        """xp bf16 TILE [1, 1, n T, D] -> (h bf16 [1, 1, T, D] (before the sublayer norm), post [1, 1, T, n],
        comb [1, 1, T, n n]) (fp32)."""
        n, d, m = self.n, self.hidden, self.m
        rows = xp.shape[-2]
        t = rows // n
        z = self._mm(xp, self.fn_p)  # [n T, n * 32] fp32: every block of every row
        z = ttnn.multiply(ttnn.reshape(z, (1, rows // 32, 32, n * _BLK)), m.proj)  # keep row's own block
        z = ttnn.reshape(z, (1, 1, rows, n * _BLK))
        w = ttnn.slice(z, (0, 0, 0, 0), (1, 1, rows, _BLK))
        for i in range(1, n):
            w = ttnn.add(w, ttnn.slice(z, (0, 0, 0, i * _BLK), (1, 1, rows, (i + 1) * _BLK)))
        ttnn.deallocate(z)
        ss = ttnn.rms_norm_pre_all_gather(xp, dtype=ttnn.float32, compute_kernel_config=self.ckc)  # col 0: sum x^2
        ss = ttnn.slice(ss, (0, 0, 0, 0), (1, 1, rows, 1))
        w = ttnn.add(w, ttnn.multiply(ss, m.e_ss))  # [n T, 32]: cols 0..23 the row's projection, col 24 its x^2
        # fold each token's n rows: RM [n T, 32] is [T, n * 32]
        w = ttnn.to_layout(w, RM, memory_config=DRAM)
        w = ttnn.to_layout(ttnn.reshape(w, (1, 1, t, n * _BLK)), ttnn.TILE_LAYOUT, memory_config=DRAM)
        f = ttnn.slice(w, (0, 0, 0, 0), (1, 1, t, _BLK))
        for i in range(1, n):
            f = ttnn.add(f, ttnn.slice(w, (0, 0, 0, i * _BLK), (1, 1, t, (i + 1) * _BLK)))
        mw = (2 + n) * n
        inv = ttnn.rsqrt(ttnn.add(ttnn.multiply(ttnn.slice(f, (0, 0, 0, mw), (1, 1, t, mw + 1)), 1.0 / (n * d)),
                                  self.hcon.norm_eps))  # fmt: skip
        mixes = ttnn.multiply(ttnn.slice(f, (0, 0, 0, 0), (1, 1, t, mw)), inv)
        pre, post, comb = ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn(
            mixes, self.hcon.consts, n, self.hcon.iters, self.hcon.hc_eps
        )
        r4 = lambda u: ttnn.reshape(u, (1, 1, t, u.shape[-1]))
        pre, post, comb = r4(pre), r4(post), r4(comb)
        # h = A X
        a = ttnn.repeat(pre, ttnn.Shape((1, 1, 1, 32)))  # [T, 128]: column 4 r + i = pre[t, i]
        a = ttnn.multiply(ttnn.reshape(a, (1, t // 32, 32, 32 * n)), m.a)
        h = self._mm(a, ttnn.reshape(xp, (1, t // 32, 32 * n, d)), dtype=ttnn.bfloat16)
        return ttnn.reshape(h, (1, 1, t, d)), post, comb

    def post(self, y: ttnn.Tensor, xp: ttnn.Tensor, post: ttnn.Tensor, comb: ttnn.Tensor) -> ttnn.Tensor:
        """y [1, 1, T, D] the sublayer output, xp the packed input streams -> packed output streams (bf16)."""
        n, d, m = self.n, self.hidden, self.m
        rows = xp.shape[-2]
        t = rows // n
        # B: rows n t + j, columns n (t mod 8) + i -> C_t[i, j]  (comb[n i + j] = C[i, j])
        ct = ttnn.to_layout(comb, RM, memory_config=DRAM)
        ct = ttnn.permute(ttnn.reshape(ct, (1, t, n, n)), (0, 1, 3, 2))  # [t, j, i]
        ct = ttnn.to_layout(ttnn.reshape(ct, (1, 1, rows, n)), ttnn.TILE_LAYOUT, memory_config=DRAM)
        b = ttnn.repeat(ct, ttnn.Shape((1, 1, 1, 32 // n)))  # [n T, 32]
        b = ttnn.multiply(ttnn.reshape(b, (1, rows // 32, 32, 32)), m.b)
        mix = self._mm(b, ttnn.reshape(xp, (1, rows // 32, 32, d)), rows_per_core=True)  # [1, n T / 32, 32, D] fp32
        # P: rows n t + j, column t mod 32 -> post[t, j]
        pf = ttnn.to_layout(post, RM, memory_config=DRAM)
        pf = ttnn.to_layout(ttnn.reshape(pf, (1, 1, rows, 1)), ttnn.TILE_LAYOUT, memory_config=DRAM)
        p = ttnn.multiply(ttnn.reshape(pf, (1, t // 32, 32 * n, 1)), m.p)  # [T / 32, 128, 32]
        yo = self._mm(p, ttnn.reshape(y, (1, t // 32, 32, d)), rows_per_core=True)  # [1, T / 32, 128, D] fp32
        out = ttnn.add(
            ttnn.reshape(mix, (1, 1, rows, d)), ttnn.reshape(yo, (1, 1, rows, d)), dtype=ttnn.bfloat16,
            memory_config=DRAM,
        )  # fmt: skip
        ttnn.deallocate(mix)
        ttnn.deallocate(yo)
        return out
