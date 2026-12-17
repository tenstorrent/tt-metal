# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``dyn_conv_apply``: the Dflash2 grouped dynamic 2-tap conv of one 32-row block as ONE program (K-E phase 2), replacing the stock chain of 2 expand matmuls + 2 adds + shift
matmul + 2 multiplies + 1 add (8 programs, fp32 islands). Per layer the conv costs one stock matmul ``D = x @ kernel_projection`` ([32, 4G] fp32, all four convs of the sublayer at once)
and one ``dyn_conv_apply`` per use (pre, post): 3 programs per sublayer instead of 20.

    out[r, n] = (E0[r, n] + base0[n]) * x[r, n] + (E1[r, n] + base1[n]) * xs[r, n]
    E_k[r, n] = D[r, (2 m + k) G + (n // GS)],   xs[r] = x[r - 1] inside each 8-row lane block, 0 at its first row,   m = 0 (pre conv) / 1 (post conv)

``reference_apply`` is the host oracle (fp32 ops in the kernel's order, one RNE to bf16); ``kernels/`` documents the tile construction. Tensor contract: x bf16 TILE [1, 1, 32, H];
D fp32 TILE [1, 1, 32, 4 G]; base bf16 ROW_MAJOR [1, 1, 4, H] rows (pre0, pre1, post0, post1); out bf16 TILE [1, 1, 32, H]; GS a multiple of 16, G = H / GS a multiple of 32.
"""

from __future__ import annotations

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp

NAME = "dyn_conv"
BF16, FP32 = ttnn.bfloat16, ttnn.float32
LANE_ROWS = 8
CBS = dict(cb_x=0, cb_xs=1, cb_e0=2, cb_e1=3, cb_b0=4, cb_b1=5, cb_scr=6, cb_out=16)


def reference_apply(x, D, base, m: int, gs: int, rows: int = LANE_ROWS) -> torch.Tensor:
    """x [32 or 64, H] bf16, D [rows, 4G] fp32 (columns (pre/post, tap, group)), base [4, H] bf16 -> out [rows, H] bf16 (fp32 math in the kernel's order, RNE to bf16)."""
    xf = x.float().numpy()
    H = xf.shape[1]
    G = H // gs
    xs = np.zeros_like(xf)
    for r in range(xf.shape[0]):
        if r % rows:
            xs[r] = xf[r - 1]
    Df, bf = D.float().numpy(), base.float().numpy()
    e = [np.repeat(Df[:, (2 * m + k) * G : (2 * m + k + 1) * G], gs, axis=1) for k in range(2)]  # [32, H]
    c0 = (e[0] + bf[2 * m][None, :]).astype(np.float32)
    t0 = (xf * c0).astype(np.float32)
    c1 = (e[1] + bf[2 * m + 1][None, :]).astype(np.float32)
    t1 = (c1 * xs).astype(np.float32)
    return torch.from_numpy((t0 + t1).astype(np.float32)).to(torch.bfloat16)


def _check(name, t, dtype, layout, shape):
    if t.dtype != dtype or t.layout != layout or tuple(t.shape) != shape:
        raise ValueError(
            f"dyn_conv: {name} must be {dtype} {layout} {shape}, got {t.dtype} {t.layout} {tuple(t.shape)}"
        )


class DynConv:
    """``base`` (persistent weight, one per conv type and layer) and the geometry; ``apply(x, D, m)`` allocates and returns the bf16 TILE output."""

    def __init__(self, dev, hidden: int, gs: int, base, *, cores: int | None = None, rows: int = LANE_ROWS):
        if gs % 16 or hidden % gs or (hidden // gs) % 32 or hidden % 32:
            raise ValueError(
                f"dyn_conv: hidden {hidden} gs {gs}: gs must be a multiple of 16 and hidden / gs a multiple of 32"
            )
        _check("base", base, BF16, ttnn.ROW_MAJOR_LAYOUT, (1, 1, 4, hidden))
        self.dev, self.H, self.gs, self.G, self.base = dev, hidden, gs, hidden // gs, base
        self.tiles = hidden // 32
        if rows not in (1, 2, 4, 8, 16, 32):
            raise ValueError(f"dyn_conv: rows per lane {rows} must be a power of two <= 32")
        self.cores, self.R = cores, rows  # (R = 8: B 4, 4: B 8, 2: B 16, D-759)

    def _build(self, x, D, out, m, nt=1):
        work = fp.split_work(nt * self.tiles, self.dev, cores=self.cores)
        grid = fp.core_rectangle(work, self.dev)
        cbs = [
            fp.cb_descriptor(CBS["cb_x"], BF16, 2048, 1, grid),
            fp.cb_descriptor(CBS["cb_xs"], BF16, 2048, 1, grid),
            fp.cb_descriptor(CBS["cb_e0"], FP32, 4096, 1, grid),
            fp.cb_descriptor(CBS["cb_e1"], FP32, 4096, 1, grid),
            fp.cb_descriptor(CBS["cb_b0"], BF16, 2048, 1, grid),
            fp.cb_descriptor(CBS["cb_b1"], BF16, 2048, 1, grid),
            fp.cb_descriptor(CBS["cb_scr"], BF16, 2 * 4096 + 2 * 64 + 64, 1, grid),
            fp.cb_descriptor(CBS["cb_out"], BF16, 2048, 1, grid),
        ]
        named = dict(CBS, gs=self.gs, groups=self.G, tiles=self.tiles, lane_rows=getattr(self, "kernel_rows", self.R))
        reader = fp.reader_kernel(
            fp.kernel_source(NAME, "reader.cpp"),
            grid,
            fp.accessor_args(x) + fp.accessor_args(D) + fp.accessor_args(self.base),
            [
                (w.core, [x.buffer_address(), D.buffer_address(), self.base.buffer_address(), w.start, w.count, m])
                for w in work
            ],
            named=named,
        )
        writer = fp.writer_kernel(
            fp.kernel_source(NAME, "writer.cpp"),
            grid,
            fp.accessor_args(out),
            [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
            named=named,
        )
        compute = fp.compute_kernel(
            fp.kernel_source(NAME, "compute.cpp"),
            grid,
            [],
            [(w.core, [w.count]) for w in work],
            named=named,
            fp32_dest=True,
            unpack_to_dest_fp32=[CBS["cb_e0"], CBS["cb_e1"]],
        )
        return fp.program_descriptor([reader, writer, compute], cbs=cbs)

    def apply(self, x, D, m: int):
        nt = (
            int(x.shape[2]) // 32
        )  # D-796: 64 rows (B 8 x 8) = 2 tile rows, each its own units (a lane block of R | 32 rows never crosses a tile row)
        if nt not in (1, 2):
            raise ValueError(f"dyn_conv: x rows must be 32 or 64, got {tuple(x.shape)}")
        _check("x", x, BF16, ttnn.TILE_LAYOUT, (1, 1, 32 * nt, self.H))
        _check("D", D, FP32, ttnn.TILE_LAYOUT, (1, 1, 32 * nt, 4 * self.G))
        if m not in (0, 1):
            raise ValueError("dyn_conv: m is 0 (pre conv) or 1 (post conv)")
        out = fp.allocate((1, 1, 32 * nt, self.H), BF16, ttnn.TILE_LAYOUT, self.dev)
        fp.run_program([x, D, self.base, out], self._build(x, D, out, m, nt))
        return out
