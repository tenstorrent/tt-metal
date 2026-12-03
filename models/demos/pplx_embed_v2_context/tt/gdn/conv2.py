# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GDN conv2: causal depthwise conv (K=4) + SiLU + the q/k L2 norm (q scale folded) as one ttnn.generic_op, writing
q and k HEAD-MAJOR for the fused recurrence prim (which then skips its in-kernel q/k norm: the producers are the
recurrence's bottleneck) and v token-major.

    y[b, t, ch] = silu(sum_d w[ch, 3 - d] * x[b, t - d, ch])     (x[b, t < 0] = 0: every sequence starts fresh)
    q = y_q * scale * rsqrt(sum_head(y_q^2) + eps),  k = y_k * rsqrt(sum_head(y_k^2) + eps),  v = y_v

x: [*, N, W] bfp8_b TILE, N = B*S, S % 32 == 0, conv channels at columns [0, Q + K + V). Outputs with row folding f
(f consecutive rows form one recurrence sequence, B % f == 0): q, k [B/f * H, f*S/32, 32, Dh] bf16 TILE, v
[B/f, f*S, V] bf16 TILE. The history resets at every original sequence start in-kernel, so packed rows are exact
whatever the padding holds. Kernels in ./kernels (conv2_*), paths absolute from __file__. The taps run on the FPU in fp32 dest at HiFi2; SiLU and the
norm's rsqrt run on the pack thread; the norm uses the Gram diagonal of y.
"""

from __future__ import annotations

import os
import struct

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TILE = 32
DT = 4  # column tiles per head block (head dim 128)


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


class GdnConv2:
    def __init__(self, device, conv_w: torch.Tensor, num_heads: int, head_dim: int, scale: float, eps: float = 1e-6):
        """conv_w: torch [channels, 1, 4] (depthwise Conv1d weight), channels = 3 * num_heads * head_dim (q|k|v)."""
        ch, _, kk = conv_w.shape
        assert kk == 4 and head_dim == DT * TILE and ch == 3 * num_heads * head_dim
        self.device, self.nh, self.hd, self.ch = device, num_heads, head_dim, ch
        self.Ct = ch // TILE
        dram = ttnn.DRAM_MEMORY_CONFIG
        w = conv_w[:, 0, :].float()  # [ch, 4]; tap d (x[t - d]) multiplies w[:, 3 - d]
        diag = torch.zeros(self.Ct, 4, TILE, TILE)
        idx = torch.arange(TILE)
        for c in range(self.Ct):
            for d in range(4):
                diag[c, d, idx, idx] = w[c * TILE : (c + 1) * TILE, 3 - d]
        self.w_diag = ttnn.from_torch(
            diag.reshape(self.Ct * 4 * TILE, TILE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
            memory_config=dram,
        )
        cs = 1.0 / (scale * scale)
        cvals = torch.cat([torch.full((TILE, TILE), cs), torch.ones(TILE, TILE), torch.eye(TILE)])  # + identity
        self.cconst = ttnn.from_torch(cvals, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        self.eps_q, self.eps_k = _f32_bits(eps * cs), _f32_bits(eps)
        self.cs_q = _f32_bits(cs)
        self.fidelity = ttnn.MathFidelity.HiFi2  # rel err 0.005 vs fp32 torch, like the kda conv's own 0.0055
        g = device.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y

    def __call__(self, x: ttnn.Tensor, b: int, s: int, fold: int = 1, out_dtype=ttnn.bfloat16):
        assert s % TILE == 0 and x.dtype == ttnn.bfloat8_b and b % fold == 0
        n = b * s
        assert x.padded_shape[-2] == n and x.padded_shape[-1] >= self.ch
        R, mt, Wt = n // TILE, s // TILE, x.padded_shape[-1] // TILE
        br, sr = b // fold, s * fold
        Rr = sr // TILE
        nh, hd = self.nh, self.hd
        dram = ttnn.DRAM_MEMORY_CONFIG
        assert out_dtype in (ttnn.bfloat16, ttnn.bfloat8_b)  # q / k / v dtype (bfp8_b halves the write and the recurrence's read)
        q = ttnn.empty((br * nh, Rr, TILE, hd), out_dtype, ttnn.TILE_LAYOUT, self.device, dram)
        k = ttnn.empty((br * nh, Rr, TILE, hd), out_dtype, ttnn.TILE_LAYOUT, self.device, dram)
        v = ttnn.empty((br, sr, nh * hd), out_dtype, ttnn.TILE_LAYOUT, self.device, dram)
        # every core takes an equal slice of the q, the k and the v units (k units carry the norm: hb-major slicing
        # would leave a third of the cores with all of it)
        G = nh * R  # units per group (q | k | v)
        ncores = self.gx * self.gy
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ranges = []
        per, rem = divmod(G, ncores)
        for i in range(ncores):
            cnt = per + (1 if i < rem else 0)
            if cnt == 0:
                break
            st = i * per + min(i, rem)
            rg = [st, cnt, G + st, cnt, 2 * G + st, cnt]
            cx, cy = i % self.gx, i // self.gx
            rd_rt[cx][cy] = [x.buffer_address(), self.w_diag.buffer_address(), self.cconst.buffer_address()] + rg
            wr_rt[cx][cy] = [q.buffer_address(), k.buffer_address(), v.buffer_address()] + rg
            cp_rt[cx][cy] = rg
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)))
        cores = ttnn.CoreRangeSet(ranges)
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        reader = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "conv2_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[R, Wt, mt] + acc(x) + acc(self.w_diag) + acc(self.cconst),
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "conv2_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[R, Rr, nh, nh] + acc(q) + acc(k) + acc(v),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "conv2_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[R, self.eps_q, self.eps_k, nh, self.cs_q],
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=self.fidelity, math_approx_mode=False, fp32_dest_acc_en=True),
        )

        def cb(idx, n_tiles, fmt=ttnn.bfloat16, page=2048):
            return ttnn.CBDescriptor(
                total_size=page * n_tiles,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        # 0 act (2 units of 16) | 1 diag taps (2 head blocks of 16) | 2 constants | 3 reader scratch (xin ring, strips,
        # staging, zeros: 43136 B + align) | 4 y (3 units: pipelined) | 6 inv (diagonal scaling tile) | 16 out
        cbs = [
            cb(0, 32, ttnn.bfloat8_b, 1088), cb(1, 32), cb(2, 3), cb(3, 22), cb(4, 12),
            cb(6, 2), cb(16, 8, out_dtype, 1088 if out_dtype == ttnn.bfloat8_b else 2048),
        ]
        io = [x, self.w_diag, self.cconst, q, k, v]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
        return q, k, v
