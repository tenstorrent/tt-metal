# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GDN causal depthwise conv (K=4) + SiLU as a ttnn.generic_op (kernels in ./kernels, paths absolute from __file__):

    out[b, t, ch] = silu(sum_j w[ch, j] * x[b, t - 3 + j, ch])   (x[b, t < 0] = 0: every sequence starts fresh)

x: [*, N, W] bf16 TILE with N = B*S, S % 32 == 0, the conv channels at columns [col0, col0 + Q + K + V); outputs q, k, v
[B, S, Q|K|V] bf16 TILE. The time shift runs on the matrix engine: shifted = S_d @ x(r) + P_d @ x(r-1) with 0/1
matrices (exact), then the taps as diagonal matmuls accumulated in dest (as kda.qkv_causal_conv1d_silu does), SiLU in
place. Work = (column tile, row tile) in column-major order, split evenly over the grid, so a core streams down one
column at a time and each x tile is read once (plus one prev tile per column segment). Sequence starts zero the
history in-kernel, so packed rows need no padding condition (replaces the per-row fallback).
"""

from __future__ import annotations

import os

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TILE = 32
G, OD, OB = 8, 16, 8  # rows per compute batch; cb_out depth / max writer batch


class GdnConv:
    def __init__(self, device, conv_w: torch.Tensor, q_dim: int, k_dim: int, v_dim: int, fidelity=None):
        """conv_w: torch [channels, 1, 4] (nn.Conv1d depthwise weight), channels = q_dim + k_dim + v_dim."""
        ch, _, kk = conv_w.shape
        assert kk == 4 and ch == q_dim + k_dim + v_dim and ch % TILE == 0
        assert q_dim % TILE == 0 and k_dim % TILE == 0 and v_dim % TILE == 0
        self.device, self.ch, self.Ct = device, ch, ch // TILE
        self.Qt, self.Kt, self.Vt = q_dim // TILE, k_dim // TILE, v_dim // TILE
        self.dims = (q_dim, k_dim, v_dim)
        self.fidelity = fidelity or ttnn.MathFidelity.HiFi4
        dram = ttnn.DRAM_MEMORY_CONFIG
        w = conv_w[:, 0, :].float()  # [ch, 4], tap j multiplies x[t - 3 + j]
        diag = torch.zeros(self.Ct, 4, TILE, TILE)
        idx = torch.arange(TILE)
        for c in range(self.Ct):
            for d in range(4):
                diag[c, d, idx, idx] = w[c * TILE : (c + 1) * TILE, 3 - d]
        self.w_diag = ttnn.from_torch(
            diag.reshape(self.Ct * 4 * TILE, TILE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        mats = torch.zeros(6, TILE, TILE)  # [S1, S2, S3, P1, P2, P3]
        for d in (1, 2, 3):
            for t in range(TILE):
                if t >= d:
                    mats[d - 1, t, t - d] = 1.0  # S_d: row t <- cur row t - d
                else:
                    mats[2 + d, t, TILE + t - d] = 1.0  # P_d: row t <- prev row 32 + t - d
        self.shifts = ttnn.from_torch(
            mats.reshape(6 * TILE, TILE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        g = device.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y

    def __call__(self, x: ttnn.Tensor, b: int, s: int, col0: int = 0):
        assert s % TILE == 0 and col0 % TILE == 0 and x.dtype == ttnn.bfloat16
        n = b * s
        assert x.padded_shape[-2] == n and x.padded_shape[-1] >= col0 + self.ch
        R, mt, Wt = n // TILE, s // TILE, x.padded_shape[-1] // TILE
        dram = ttnn.DRAM_MEMORY_CONFIG
        q, k, v = (ttnn.empty((b, s, dd), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, dram) for dd in self.dims)
        total = R * self.Ct
        ncores = self.gx * self.gy
        per, rem = divmod(total, ncores)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ranges, start = [], 0
        for i in range(min(ncores, total)):
            cnt = per + (1 if i < rem else 0)
            if cnt == 0:
                break
            cx, cy = i % self.gx, i // self.gx
            rd_rt[cx][cy] = [x.buffer_address(), self.w_diag.buffer_address(), self.shifts.buffer_address(), start, cnt]
            wr_rt[cx][cy] = [q.buffer_address(), k.buffer_address(), v.buffer_address(), start, cnt]
            cp_rt[cx][cy] = [start, cnt]
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)))
            start += cnt
        cores = ttnn.CoreRangeSet(ranges)
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        reader = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "conv_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[R, Wt, col0 // TILE, mt, G, int(os.environ.get("PPLX_CONV_MODE", "0"))]
            + acc(x)
            + acc(self.w_diag)
            + acc(self.shifts),
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "conv_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[R, self.Qt, self.Kt, self.Vt, OD, OB] + acc(q) + acc(k) + acc(v),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "conv_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[R, mt, G, int(os.environ.get("PPLX_CONV_MODE", "0"))],
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=self.fidelity, math_approx_mode=False, fp32_dest_acc_en=True
            ),
        )

        def cb(idx, n_tiles):
            return ttnn.CBDescriptor(
                total_size=2048 * n_tiles,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)
                ],
            )

        cbs = [cb(0, 2 * G), cb(1, 6), cb(3, 8), cb(4, 3 * G), cb(6, 2), cb(16, OD)]
        ttnn.generic_op(
            [x, self.w_diag, self.shifts, q, k, v],
            ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs),
        )
        return q, k, v
