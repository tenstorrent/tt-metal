# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GDN decode stage of the fused decode layer (doc/MK_DESIGN.md): conv + silu, l2norm, gates, the fp32 delta-rule
recurrence and the sigmoid-gated RMSNorm for one chip's 8 v-heads and B <= 32 users. Kernels:
kernels/stages/gdn.hpp (per-RISC stage functions), gdn_sfpu.hpp (math), gdn_common.hpp (layouts). Oracle:
tt/mk/gdn_ref.py.

Tensors per chip (all interleaved; the stage reads and writes each state and conv record exactly once per step):
  x      [1,1,B,3088] bf16 (or fp32) TILE, L1 or DRAM: the in_proj row (q 512 | k 512 | v 1024 | z 1024 | a 8 | b 8)
  conv   [B*8, 1152] fp32 ROW_MAJOR DRAM: per item (b, h) its conv record (3 past inputs of the 384 channels it uses,
         q / k duplicated for the 2 v-heads of a k-head; compact plane layout, gdn_common.hpp) -> 4.6 KB per item
  state  [B, 8, 128, 128] fp32 TILE DRAM (16 contiguous pages per item), updated in place
  hc     [8, 2304] fp32 ROW_MAJOR DRAM: per head the constants (conv taps, -exp(A_log), dt_bias, norm weight) + the
         reader scatter table
  out    [1,1,B,1024] bf16 TILE, L1 (face-row writes): rows >= B untouched (zero them once)
Work split: core c of the list -> head c % 8, users c // 8, c // 8 + n / 8, ... (n = cores used, a multiple of 8).
"""

from __future__ import annotations

import math
import os
import struct
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as R

KDIR = os.path.join("models", "autoports", "qwen_qwen4_35b_a3b", "kernels", "stages")
FP32, BF16 = ttnn.float32, ttnn.bfloat16
NH, D = 8, 128
# standalone CB indices / pages: (index, dtype, page bytes, pages)
CB = dict(VEC=0, CONV=1, HC=2, S=3, VEC2=4, DELTA=5, ST=6, ON=7, SCR=8)


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import (  # noqa: E402
    REC_WORDS,
    conv_to_records,
    head_constants,
    records_to_conv,
)


# ---------------------------------------------------------------- the stage
class GdnStage:
    """One chip's GDN decode stage (one GDN layer's constants). params: per chip dict from gdn_ref.chip_slice (a list,
    one per mesh device, or one dict for a 1-device mesh)."""

    def __init__(self, device, params, *, cores: list | None = None, in_fp32: bool = False):
        self.device = device
        self.n_dev = device.get_num_devices() if hasattr(device, "get_num_devices") else 1
        plist = params if isinstance(params, (list, tuple)) else [params]
        assert len(plist) == self.n_dev, (len(plist), self.n_dev)
        hc = torch.stack([head_constants(**p) for p in plist])  # [n_dev, 8, 2304]
        self.hc = self._upload(hc, FP32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        self.in_fp32 = in_fp32
        if cores is None:
            g = device.compute_with_storage_grid_size()
            cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        self.all_cores = cores
        self.scale = 1.0 / math.sqrt(D)
        self.eps = R.EPS

    def _upload(self, t: torch.Tensor, dtype, layout, mem):
        """t [n_dev, ...] -> per-device tensor t[d]."""
        if self.n_dev == 1:
            return ttnn.from_torch(t[0], dtype=dtype, layout=layout, device=self.device, memory_config=mem)
        mapper = ttnn.ShardTensorToMesh(self.device, dim=0)
        x = ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=mapper)  # [1, ...] per device
        x = ttnn.to_device(x, self.device, memory_config=mem)
        return ttnn.reshape(x, list(t.shape[1:]))

    # ---- persistent per-user state
    def make_state(self, conv: torch.Tensor, S: torch.Tensor):
        """conv [n_dev, B, 2048, 3], S [n_dev, B, 8, 128, 128] (or without the n_dev dim on 1 device) -> (conv
        records, state) device tensors."""
        if conv.dim() == 3:
            conv, S = conv[None], S[None]
        B = conv.shape[1]
        rec = torch.stack([conv_to_records(c) for c in conv])
        rec_t = self._upload(rec, FP32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        s_t = self._upload(S.float().contiguous(), FP32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        return rec_t, s_t

    def read_state(self, rec_t, s_t, B: int, dev: int = 0):
        rec = ttnn.to_torch(ttnn.get_device_tensors(rec_t)[dev]).float()
        S = ttnn.to_torch(ttnn.get_device_tensors(s_t)[dev]).float()
        return records_to_conv(rec, B), S

    def output(self, B: int, memory_config=ttnn.L1_MEMORY_CONFIG):
        return ttnn.zeros((1, 1, B, NH * D), BF16, ttnn.TILE_LAYOUT, self.device, memory_config)

    # ---- work split
    def n_cores(self, B: int, max_cores: int | None = None) -> int:
        cap = len(self.all_cores) if max_cores is None else min(max_cores, len(self.all_cores))
        return min(NH * B, (cap // NH) * NH)

    def assignment(self, B: int, n: int):
        """[(core, head, b0, bstep, nb)] for n cores (multiple of 8)."""
        cph = n // NH
        out = []
        for c in range(n):
            h, j = c % NH, c // NH
            nb = len(range(j, B, cph))
            out.append((self.all_cores[c], h, j, cph, nb))
        return out

    # ---- program
    def cbs(self, core_ranges, cb=CB):
        def c(name, dtype, page, pages):
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=core_ranges,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb[name], data_format=dtype, page_size=page)],
            )

        return [
            c("VEC", FP32, 4096, 2),
            c("CONV", FP32, 4096, 4),
            c("HC", FP32, 4096, 2),
            c("S", FP32, 4096, 32),
            c("VEC2", FP32, 4096, 1),
            c("DELTA", FP32, 4096, 1),
            c("ST", FP32, 4096, 8),
            c("ON", BF16, 2048, 8),
            c("SCR", FP32, 4096, 1),
        ]

    def compute_config(self, cb=CB):
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )  # fmt: skip
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for n in ("VEC", "CONV", "HC", "S", "VEC2", "DELTA"):
            modes[cb[n]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        return cc

    def program(
        self, x, rec_t, s_t, out, *, B: int, reps: int = 1, max_cores: int | None = None, abl: int = 0, ts=None
    ):
        n = self.n_cores(B, max_cores)
        asg = self.assignment(B, n)
        ranges = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, *_ in asg])
        in_dram = x.memory_config().buffer_type == ttnn.BufferType.DRAM
        out_dram = out.memory_config().buffer_type == ttnn.BufferType.DRAM
        ct = [CB[k] for k in ("VEC", "CONV", "HC", "S", "VEC2", "DELTA", "ST", "ON", "SCR")]
        ct += [int(self.in_fp32), int(in_dram), int(out_dram), f32_bits(self.scale), f32_bits(self.eps),
               f32_bits(1.0 / D), int(reps)]  # fmt: skip
        addrs = [x.buffer_address(), rec_t.buffer_address(), self.hc.buffer_address(), s_t.buffer_address(),
                 out.buffer_address()]  # fmt: skip
        rt = ttnn.RuntimeArgs()
        for i, (core, h, b0, bstep, nb) in enumerate(asg):
            rt[core.x][core.y] = [h, b0, bstep, nb] + addrs + ([ts.buffer_address(), i] if ts is not None else [])
        defines = ([("GDN_ABL", str(abl))] if abl else []) + ([("GDN_TS", "1")] if ts is not None else [])

        def k(name, cfg):
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, f"gdn_standalone_{name}.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=ranges,
                compile_time_args=ct, runtime_args=rt, defines=defines, config=cfg,
            )  # fmt: skip

        kernels = [
            k("reader", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                          noc=ttnn.NOC.RISCV_0_default)),
            k("writer", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1,
                                                          noc=ttnn.NOC.RISCV_1_default)),
            k("compute", self.compute_config()),
        ]  # fmt: skip
        cbs = self.cbs(ranges)
        if ts is not None:
            cbs.append(ttnn.CBDescriptor(total_size=4096, core_ranges=ranges, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=9, data_format=FP32, page_size=4096)]))  # fmt: skip
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

    def __call__(self, x, rec_t, s_t, out, *, B: int, reps: int = 1, max_cores: int | None = None, abl: int = 0):
        """Standalone step: out <- gated o rows; rec_t / s_t updated in place (abl: timing ablation, gdn.hpp)."""
        pd = self.program(x, rec_t, s_t, out, B=B, reps=reps, max_cores=max_cores, abl=abl)
        ttnn.generic_op([x, rec_t, self.hc, s_t, out], pd)
        return out

    def timeline(self, x, rec_t, s_t, out, *, B: int, max_cores=None):
        """One standalone step with the GDN_TS probe -> (assignment, stamps [n_cores, 128] int64 cycles relative to the
        earliest reader start; 0 = unset). Words: reader 0 start, 1+3j inputs in, 2+3j scattered, 3+3j state in;
        compute 32 start, 33+3j W1, 34+3j W2..5, 35+3j W6; writer 64 start, 65+j item done, 127 end."""
        n = self.n_cores(B, max_cores)
        ts = ttnn.zeros((n, 128), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
        pd = self.program(x, rec_t, s_t, out, B=B, max_cores=max_cores, ts=ts)
        ttnn.generic_op([x, rec_t, self.hc, s_t, out, ts], pd)
        t = ttnn.to_torch(ttnn.get_device_tensors(ts)[0]).to(torch.int64) & 0xFFFFFFFF
        ttnn.deallocate(ts)
        t0 = t[:, 0][t[:, 0] > 0].min()
        rel = torch.where(t > 0, t - t0, torch.zeros_like(t))
        return self.assignment(B, n), rel

    def time_us(
        self, x, rec_t, s_t, out, *, B: int, reps: int = 50, runs: int = 5, max_cores=None, abl: int = 0
    ) -> float:
        """Per-step µs: (t(reps) - t(1)) / (reps - 1), the stage looped inside one program (host wall clock, best of
        runs). The looped steps race on the state (timing only)."""

        def t(r):
            best = 1e9
            for _ in range(runs + 1):
                ttnn.synchronize_device(self.device)
                t0 = time.perf_counter()
                self(x, rec_t, s_t, out, B=B, reps=r, max_cores=max_cores, abl=abl)
                ttnn.synchronize_device(self.device)
                best = min(best, time.perf_counter() - t0)
            return best

        t1, tn = t(1), t(reps)
        return (tn - t1) / (reps - 1) * 1e6


def floor_us(B: int, dram_gbs: float = 512.0) -> dict:
    """The stage's floors per chip: DRAM bytes (state r+w, conv records r+w) / 512 GB/s."""
    state = B * NH * D * D * 4 * 2
    conv = B * NH * REC_WORDS * 4 * 2
    return dict(bytes=state + conv, dram_us=(state + conv) / (dram_gbs * 1e3))
