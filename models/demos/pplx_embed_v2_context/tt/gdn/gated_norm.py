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
from models.demos.pplx_embed_v2_context.tt import placement
from models.demos.pplx_embed_v2_context.tt.gdn.cores import first_cores

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TILE = 32
TB = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}
# compute v2 (kernels/gnorm2_compute.cpp): one dest acquire per pass, (o*inv)*w*s by dest-reuse multiplies
DF = os.environ.get("PPLX_GNORM_DF", "0") == "1"  # A/B: 3-deep o/z/out CBs + flush-only writer
# v2 compute: no gain while the op was bandwidth-bound on fp32 o; with bf16 o from the recurrence it is
# compute-bound -> default v2 (PPLX_GNORM_V=1 reverts). PPLX_GNORM_SILU32=1: fp32-grade SiLU
GNORM_V = os.environ.get("PPLX_GNORM_V", "2")  # 3 = gnorm3_compute.cpp: v2 with every SFPU op on the pack thread
V2_COMPUTE = GNORM_V in ("2", "3", "4", "5")  # 4 = gnorm4_compute.cpp: v2 software-pipelined B(i), A(i+1), C(i)
SILU32 = os.environ.get("PPLX_GNORM_SILU32", "0") == "1"
# A/B: dtype of the compute's intermediate CBs (sq, inv, silu(z)); bf16 halves their unpack / pack bytes
MID = {"f32": ttnn.float32, "bf16": ttnn.bfloat16}[os.environ.get("PPLX_GNORM_MID", "f32")]
FID = {"4": ttnn.MathFidelity.HiFi4, "3": ttnn.MathFidelity.HiFi3, "2": ttnn.MathFidelity.HiFi2}[
    # HiFi3: HiFi2 + v2 + bf16 SiLU failed the accuracy check at 32x16; HiFi3 gave cos 0.99420 for
    # 0.426 -> 0.447 ms/GDN layer. 2 = the HiFi2 path
    os.environ.get("PPLX_GNORM_FID", "2")  # default 2, see gated_deltanet.gdn_flags
]
# DRAM hot spot (as GATES_STAGGER in gates.py): every core read the same Vt weight tiles and the same 1/V
# tile at kernel start. With STAGGER the weight / 1/V tensors hold REP identical copies and core i reads copy i % REP.
# Bit-identical. PPLX_GNORM_STAGGER=0 reverts.
GNORM_STAGGER = os.environ.get("PPLX_GNORM_STAGGER", "1") == "1"
REP = 16


class GatedNorm:
    def __init__(self, device, weight: torch.Tensor, eps: float, num_heads: int):
        v = weight.numel()
        assert v % TILE == 0
        self.device, self.eps, self.H, self.V, self.Vt = device, float(eps), num_heads, v, v // TILE
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.w_full = ttnn.from_torch(
            weight.float().reshape(1, v).expand(TILE * REP, v).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )  # every row = the norm weight; REP tile rows (copy r = pages r*Vt .. r*Vt + Vt-1)
        self.inv_v = ttnn.from_torch(
            torch.full((TILE * REP, TILE), 1.0 / v),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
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
        assert s % TILE == 0 and goff % TILE == 0
        mt = s // TILE
        wt = z.padded_shape[-1] // TILE
        out = ttnn.empty(
            (1, 1, b * s, H * V),
            out_dtype,
            ttnn.TILE_LAYOUT,
            self.device,
            placement.mem(self.device, (b * s, H * V), out_dtype, "gnorm"),
        )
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
                           self.inv_v.buffer_address(), start, cnt, (i % REP) if GNORM_STAGGER else 0]  # fmt: skip
            wr_rt[x][y] = [out.buffer_address(), start, cnt]
            cp_rt[x][y] = [cnt]
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)))
            start += cnt
        cores = first_cores(self.gx, len(ranges))
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        # PPLX_GNORM_PIPE=N (read per call, default 0 = off): pipelined reader (kernels/gnorm_reader2.cpp,
        # N - 1 work items of o / z in flight on NoC transaction ids, N-deep o / z / out CBs) + flush-only writer
        pipe = int(os.environ.get("PPLX_GNORM_PIPE", "0"))
        pipe = pipe if (pipe >= 2 and GNORM_V != "5") else 0
        eps_bits = struct.unpack("<I", struct.pack("<f", self.eps))[0]
        reader = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gnorm_reader2.cpp" if pipe else "gnorm_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Vt, H, mt, wt, goff // TILE, fold]
            + acc(o)
            + acc(z)
            + acc(self.w_full)
            + acc(self.inv_v)
            + ([pipe] if pipe else []),
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "gnorm_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Vt, H, mt, int(DF or pipe > 0)] + acc(out),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=FID, math_approx_mode=False, fp32_dest_acc_en=True)
        compute = ttnn.KernelDescriptor(
            kernel_source=os.path.join(
                KDIR,
                (f"gnorm{GNORM_V}_compute.cpp" if GNORM_V in ("3", "4", "5") else "gnorm2_compute.cpp")
                if V2_COMPUTE and Vt <= 4
                else "gnorm_compute.cpp",
            ),  # fmt: skip
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Vt, eps_bits],
            runtime_args=cp_rt,
            config=cc,
            defines=[("GNORM_SILU32", "1" if SILU32 else "0")]
            + ([("GNORM_DBG_PASSTHRU", "1")] if os.environ.get("PPLX_GNORM_DBG") == "passthru" else [])
            + (
                [("GNORM_DBG_NOSILU", "1")] if os.environ.get("PPLX_GNORM_DBG") == "nosilu" else []
            )  # timing probe: no SiLU (wrong numerics)
            + ([("CONV2_PROF", "1")] if os.environ.get("PPLX_GNORM_PROF", "0") == "1" else [])  # profiler zones
            # default ON: bit-identical, 8x512 0.1125 -> 0.1008, 16x512 0.2038 -> 0.1811 ms
            + ([("GNORM_SILUT", "1")] if os.environ.get("PPLX_GNORM_SILUT", "1") == "1" else [])  # =0 reverts
            # polynomial SiLU (kernels/conv2_silup.hpp), NOT bit-identical (accuracy-checked), default ON; =0 reverts
            + ([("GNORM_SILUP", "1")] if os.environ.get("PPLX_GNORM_SILUP", "1") == "1" else []),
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
            cb(0, o.dtype, (4 if GNORM_V == "5" else pipe if pipe else 3 if DF else 2) * Vt),
            cb(1, z.dtype, (4 if GNORM_V == "5" else pipe if pipe else 3 if DF else 2) * Vt),
            cb(2, b16, Vt),
            cb(3, b16, 1),
            cb(4, MID if V2_COMPUTE else f32, (2 if GNORM_V == "5" else 1) * Vt),  # v5: K = 2 items per pass
            cb(5, MID if V2_COMPUTE else f32, 2 if GNORM_V == "5" else 1),
            cb(6, MID if V2_COMPUTE else f32, (2 if GNORM_V in ("4", "5") else 1) * Vt),  # v4: s(i) and s(i+1)
            cb(7, f32, Vt),
            cb(16, out_dtype, (4 if GNORM_V == "5" else pipe if pipe else 3 if DF else 2) * Vt),
        ]
        ttnn.generic_op(
            [o, z, self.w_full, self.inv_v, out],
            ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs),
        )
        return out
