# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GDN fused gates as a ttnn.generic_op (kernels in ./kernels, paths absolute from __file__). One pass over x:

    beta = sigmoid(x @ W_b);  g = -exp(A_log) * softplus(x @ W_a + dt_bias);  xm = x * token_mask (optional)

x: [1, 1, N, hidden] bf16 or bfp8_b TILE (N = B*S, S % 32 == 0); token_mask: [1, 1, N, 1] bf16 TILE or None. beta / g:
[B, S, HV] fp32 TILE (the chunk_gated_delta_rule layout); xm: like x. [W_a | W_b] is one bf16 [hidden, 32] tile column (a in
columns 0..HV-1, b in 16..16+HV-1, zero padded), HiFi2 with fp32 dest. Replaces the mask multiply, the ba linear, two
slices, sigmoid, add and the softplus multiply. One work item = one 32-token row tile, spread evenly over the grid.
"""

from __future__ import annotations

import os
import struct

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TILE = 32
TB = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}  # page sizes by format
GATES_FID = ttnn.MathFidelity.HiFi2  # bit-exact with HiFi4 for bfp8 x times bf16 W
# added to g at the first token of a sequence folded behind another one (gdn_fold): exp(-20) ~ 2e-9 resets the
# recurrence state there; -20 rather than -60 keeps the rounding of the chunk's cumulative g small
G_RESET = -20.0
# DRAM hot spot: all cores read the same 64 KB weight column in the same page order and the same dt / -exp(A) / reset
# tiles at kernel start, so their reads convoy on one bank at a time. Core i reads the weight pages starting at page
# i % Kt (same CB placement) and its own replica (page i % CONST_REP) of the constant tiles.
CONST_REP = 16
_bits = lambda f: struct.unpack("<I", struct.pack("<f", float(f)))[0]


class GdnGates:
    def __init__(self, device, w_ba: torch.Tensor, dt_bias: torch.Tensor, neg_exp_a: torch.Tensor, num_heads: int):
        """w_ba: torch [2*HV, hidden] (b rows then a rows, nn.Linear layout); dt_bias / neg_exp_a: [HV]; HV <= 16."""
        hv = num_heads
        hidden = w_ba.shape[1]
        assert hv <= TILE // 2 and hidden % TILE == 0 and w_ba.shape[0] == 2 * hv
        self.device, self.H, self.hidden, self.Kt = device, hv, hidden, hidden // TILE
        dram = ttnn.DRAM_MEMORY_CONFIG

        def rowtile(vec):
            t = torch.zeros(TILE, TILE)
            t[:, :hv] = vec.float().reshape(1, hv)
            t = t.repeat(CONST_REP, 1)  # CONST_REP identical tiles, one page per replica
            return ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)

        # ONE weight tile column [W_a | W_b] (a in columns 0..HV-1, b in 16..16+HV-1): every core reads 64 KB of weights
        # (the x read is ~half of the traffic once x is bfp8); the writer moves the b faces (1, 3) into beta's columns
        # 0..15 (faces 0, 2).
        w = torch.zeros(hidden, TILE)
        w[:, :hv] = w_ba[hv:].float().t()
        w[:, TILE // 2 : TILE // 2 + hv] = w_ba[:hv].float().t()
        self.w_ab = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        self.dt, self.na = rowtile(dt_bias), rowtile(neg_exp_a)
        rs = torch.zeros(TILE, TILE)
        rs[0, :hv] = G_RESET
        rs = rs.repeat(CONST_REP, 1)
        self.rs = ttnn.from_torch(rs, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        g = device.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y

    def __call__(
        self, x: ttnn.Tensor, b: int, s: int, token_mask: ttnn.Tensor | None = None, inplace: bool = False, fold: int = 1
    ):
        """Returns (beta, g, xm) with xm None when token_mask is None. inplace: the masked rows are written back into
        x itself (only row tiles with padding; x must not be read by anyone else afterwards) and xm is x."""
        Kt, H = self.Kt, self.H
        n = b * s
        assert s % TILE == 0 and x.padded_shape[-1] == self.hidden and x.padded_shape[-2] == n
        dram = ttnn.DRAM_MEMORY_CONFIG
        has_mask = token_mask is not None
        beta = ttnn.empty((b, s, H), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram)
        g = ttnn.empty((b, s, H), ttnn.float32, ttnn.TILE_LAYOUT, self.device, dram)
        inplace = inplace and has_mask
        if inplace:
            xm = x
        else:
            xm = ttnn.empty((1, 1, n, self.hidden), x.dtype, ttnn.TILE_LAYOUT, self.device, dram) if has_mask else None
        msrc = token_mask if has_mask else x  # dummy accessor when unmasked (never read)
        xmdst = xm if has_mask else beta  # dummy accessor when unmasked (never written)
        total = n // TILE
        ncores = self.gx * self.gy
        per, rem = divmod(total, ncores)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ranges, start = [], 0
        for i in range(min(ncores, total)):
            cnt = per + (1 if i < rem else 0)
            if cnt == 0:
                break
            cx, cy = i % self.gx, i // self.gx
            rd_rt[cx][cy] = [x.buffer_address(), msrc.buffer_address(), self.w_ab.buffer_address(), self.dt.buffer_address(), self.na.buffer_address(), start, cnt,
                             self.rs.buffer_address(), i % Kt, i % CONST_REP]  # fmt: skip
            wr_rt[cx][cy] = [beta.buffer_address(), g.buffer_address(), xmdst.buffer_address(), start, cnt,
                             msrc.buffer_address()]  # fmt: skip
            cp_rt[cx][cy] = [cnt, start]
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)))
            start += cnt
        cores = ttnn.CoreRangeSet(ranges)
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        hm = int(has_mask)
        reader = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gates_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Kt, hm] + acc(x) + acc(msrc) + acc(self.w_ab) + acc(self.dt) + acc(self.na) + acc(self.rs),
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gates_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Kt, hm, int(inplace)] + acc(beta) + acc(g) + acc(xmdst) + acc(msrc),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=GATES_FID, math_approx_mode=False, fp32_dest_acc_en=True)
        compute = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gates_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Kt, hm, _bits(1.0), _bits(1.0), _bits(20.0), s // TILE, fold],
            runtime_args=cp_rt,
            config=cc,
        )

        def cb(idx, dt, n_tiles):
            page = TB[dt]
            return ttnn.CBDescriptor(
                total_size=page * n_tiles,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
            )

        f32, b16 = ttnn.float32, ttnn.bfloat16
        cbs = [
            cb(0, x.dtype, 2 * Kt),
            cb(1, msrc.dtype, 2),
            cb(2, b16, Kt),
            cb(4, f32, 1),
            cb(5, f32, 1),
            cb(6, f32, 1),
            cb(7, f32, 1),
            cb(16, f32, 2),
            cb(17, f32, 2),
            cb(18, x.dtype, Kt),
            cb(19, msrc.dtype, 1),
        ]
        io = [x, msrc, self.w_ab, self.dt, self.na, self.rs, beta, g] + ([] if xmdst is x else [xmdst])
        ttnn.generic_op(
            io,
            ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs),
        )
        return beta, g, xm
