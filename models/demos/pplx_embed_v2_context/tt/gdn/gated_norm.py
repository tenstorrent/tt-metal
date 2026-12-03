# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GDN fused gated RMSNorm as a ttnn.generic_op (kernels in ./kernels, paths absolute from __file__):

    out[b, t, h*V:(h+1)*V] = o[b*H + h, t] * rsqrt(mean(o[b*H + h, t]^2) + eps) * w * silu(z[b, t, goff + h*V ...])

o: head-major [B*H, S, V] fp32 TILE (chunk_gated_delta_rule output_head_major); z: token-major [*, B*S, Wz] bf16 TILE,
head h's gate at columns goff + h*V (read in place, e.g. from a fused projection); out: token-major [1, 1, B*S, H*V]
bf16 TILE. Replaces kda.sigmoid_gated_rms_norm (norm * w * sigmoid(z)) + the separate `* z` multiply (one DRAM pass
fewer). One work item = (b*H + h, 32-token tile row), spread evenly over the compute grid.
"""

from __future__ import annotations

import os
import struct

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TILE = 32
TB = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}
FID = ttnn.MathFidelity.HiFi2  # very short rows run on the precise twin
# DRAM hot spot: every core read the same Vt weight tiles and the same 1/V tile at kernel start. The weight and 1/V
# tensors hold REP identical copies and core i reads copy i % REP.
REP = 16


class GatedNorm:
    def __init__(self, device, weight: torch.Tensor, eps: float, num_heads: int):
        v = weight.numel()
        assert v % TILE == 0
        self.device, self.eps, self.H, self.V, self.Vt = device, float(eps), num_heads, v, v // TILE
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.w_full = ttnn.from_torch(
            weight.float().reshape(1, v).expand(TILE * REP, v).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=device, memory_config=dram,
        )  # every row = the norm weight; REP tile rows (copy r = pages r*Vt .. r*Vt + Vt-1)
        self.inv_v = ttnn.from_torch(
            torch.full((TILE * REP, TILE), 1.0 / v), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
            memory_config=dram,
        )
        g = device.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y

    def __call__(
        self, o: ttnn.Tensor, z: ttnn.Tensor, b: int, s: int, goff: int = 0, out_dtype=ttnn.bfloat16, fold: int = 1
    ) -> ttnn.Tensor:
        """fold f: o is head-major over rows folded f at a time, [(B/f)*H, f*S, V] (sequence b = rows b of fold b//f)."""
        assert b % fold == 0
        H, V, Vt = self.H, self.V, self.Vt
        assert s % TILE == 0 and goff % TILE == 0 and Vt <= 4  # the compute kernel does one dest half per pass
        mt = s // TILE
        wt = z.padded_shape[-1] // TILE
        out = ttnn.empty((1, 1, b * s, H * V), out_dtype, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
        total = b * H * mt
        ncores = self.gx * self.gy
        per, rem = divmod(total, ncores)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ranges, start = [], 0
        for i in range(min(ncores, total)):
            cnt = per + (1 if i < rem else 0)
            if cnt == 0:
                break
            x, y = i % self.gx, i // self.gx
            rd_rt[x][y] = [o.buffer_address(), z.buffer_address(), self.w_full.buffer_address(),
                           self.inv_v.buffer_address(), start, cnt, i % REP]  # fmt: skip
            wr_rt[x][y] = [out.buffer_address(), start, cnt]
            cp_rt[x][y] = [cnt]
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)))
            start += cnt
        cores = ttnn.CoreRangeSet(ranges)
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        eps_bits = struct.unpack("<I", struct.pack("<f", self.eps))[0]
        reader = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gnorm_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Vt, H, mt, wt, goff // TILE, fold] + acc(o) + acc(z) + acc(self.w_full) + acc(self.inv_v),
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gnorm_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Vt, H, mt] + acc(out),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=FID, math_approx_mode=False, fp32_dest_acc_en=True)
        compute = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gnorm_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Vt, eps_bits],
            runtime_args=cp_rt,
            config=cc,
        )

        def cb(idx, dt, n):
            page = TB[dt]
            return ttnn.CBDescriptor(
                total_size=page * n,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
            )

        f32, b16 = ttnn.float32, ttnn.bfloat16
        cbs = [
            cb(0, o.dtype, 2 * Vt),
            cb(1, z.dtype, 2 * Vt),
            cb(2, b16, Vt),
            cb(3, b16, 1),
            cb(4, f32, Vt),  # o^2
            cb(5, f32, 1),  # inverse rms
            cb(6, f32, Vt),  # silu(z)
            cb(7, f32, Vt),
            cb(16, out_dtype, 2 * Vt),
        ]
        ttnn.generic_op(
            [o, z, self.w_full, self.inv_v, out], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
        )
        return out
