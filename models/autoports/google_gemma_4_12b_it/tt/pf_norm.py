# SPDX-License-Identifier: Apache-2.0
"""Row-local RMSNorm over the hidden width for prefill, on as many cores as the rows allow (kernels/pf_norm_*.cpp).

ttnn's interleaved rms_norm gives one tile row (32 token rows) to one core: 4 cores at 128 tokens. Here a tile row's
WT hidden tiles are split into P fixed parts of T tiles; G cores share a tile row (K = P / G parts each) and exchange
their part sums. The arithmetic of a row (part sums, their left-to-right total, the element-wise fp32 SFPU work) is
the same for every G and every M, so a row's output does not depend on how many rows are in the pass: a resumed
prefill stays bit-exact.

Two forms:
* plain: out = a * rsqrt(mean(a^2) + eps) [* gamma], out bf16 (or fp32);
* residual: r = (x + norm(a) * gamma) * scalar (fp32 residual stream) and n = norm(r) (bf16, the next matmul's
  input). One op replaces rms_norm + add [+ multiply] + rms_norm + typecast.
"""
from __future__ import annotations

import os
import struct

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels")
TILE = 32
FTB, BTB = 4096, 2048
SYNC_PAGE = 32


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _cb(crs, idx, ntiles, dt, page):
    return ttnn.CBDescriptor(
        total_size=ntiles * page,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
    )


class PrefillNorm:
    def __init__(self, dev, eps, hidden, parts=12):
        self.dev = dev
        self.eps = float(eps)
        self.wt = hidden // TILE
        self.P = parts
        assert self.wt % parts == 0
        self.T = self.wt // parts
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for x in range(g.x) for y in range(g.y)]
        self.virt = {(c.x, c.y): dev.worker_core_from_logical_core(c) for c in self.cores}
        self.max_g = int(os.environ.get("GEMMA4_PF_NORM_MAX_G", parts))
        # 1: FPU element-wise form (ttnn-like operand precision, fewer SFPU passes); 0: exact fp32 SFPU form
        self.fpu = int(os.environ.get("GEMMA4_PF_NORM_FPU", "0"))
        self._progs = {}

    def gamma_tile(self, w: torch.Tensor):
        """[hidden] weight -> bf16 tile tensor [1, 1, 32, hidden] (every row = w), the layout the kernel reads."""
        w = w.float().reshape(1, 1, 1, -1).expand(1, 1, TILE, -1).contiguous()
        return ttnn.from_torch(
            w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def _plan(self, R):
        """[(core, n_units, r0, rstride, c, peers)] and G."""
        nc = len(self.cores)
        gs = [g for g in range(1, self.P + 1) if self.P % g == 0 and g <= self.max_g and R * g <= nc]
        G = max(gs) if gs else 1
        plan = []
        if R * G <= nc:
            for r in range(R):
                peers = [self.cores[r * G + c] for c in range(G)]
                for c in range(G):
                    plan.append((self.cores[r * G + c], 1, r, 0, c, peers))
        else:  # G = 1, rows round robin
            for i, core in enumerate(self.cores):
                n = len(range(i, R, nc))
                if n:
                    plan.append((core, n, i, nc, 0, [core]))
        return plan, G

    def _program(self, R, mode, a_fp32, has_g, want_n, out_fp32):
        key = (R, mode, a_fp32, has_g, want_n, out_fp32, self.fpu)
        if key in self._progs:
            return self._progs[key]
        plan, G = self._plan(R)
        K = self.P // G
        T = self.T
        NT = K * T
        cores = [p[0] for p in plan]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        rt_r, rt_w, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for core, n, r0, rs, c, peers in plan:
            rt_r[core.x][core.y] = [n, r0, rs, c]
            pa = []
            for p in peers:
                v = self.virt[(p.x, p.y)]
                pa += [v.x, v.y]
            rt_w[core.x][core.y] = [n, r0, rs, c] + pa
            rt_c[core.x][core.y] = [n]
        a_tb = FTB if a_fp32 else BTB
        out_tb = FTB if out_fp32 else BTB
        named = dict(
            mode=mode,
            a_tb=a_tb,
            has_g=int(has_g),
            want_n=int(want_n),
            out_tb=out_tb,
            t=T,
            k=K,
            p=self.P,
            g=G,
            wt=self.wt,
            inv_w_bits=_bits(1.0 / (self.wt * TILE)),
            eps_bits=_bits(self.eps),
            fpu=self.fpu,
        )

        def dm(src, rt, ncommon, proc, noc):
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, src),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                named_compile_time_args=list(named.items()),
                runtime_args=rt,
                common_runtime_args=[0] * ncommon,
                config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc),
            )

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        # CBs copied to DST on the SFPU path: X, PARTS, PARTS2, S, R (and A when fp32); the FPU form copies only X
        fp32_cbs = [1] if self.fpu else [1, 5, 6, 7, 8] + ([0] if a_fp32 else [])
        for i in fp32_cbs:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        vec = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
            ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
        )
        cc.unpack_to_dest_mode = vec(modes) if vec else modes
        comp = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "pf_norm_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            named_compile_time_args=list(named.items()),
            runtime_args=rt_c,
            common_runtime_args=[0],
            config=cc,
        )
        kernels = [
            dm("pf_norm_reader.cpp", rt_r, 3, ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
            dm("pf_norm_writer.cpp", rt_w, 2, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
            comp,
        ]
        f32, b16 = ttnn.float32, ttnn.bfloat16
        cbs = [
            # the exchange targets first, so their addresses agree on every core
            _cb(crs, 5, self.P, f32, FTB),
            _cb(crs, 6, self.P, f32, FTB),
            _cb(crs, 0, NT, f32 if a_fp32 else b16, a_tb),
            _cb(crs, 1, 2 * T, f32, FTB),
            _cb(crs, 2, 2 * T, b16, BTB),
            _cb(crs, 3, T, f32, FTB),
            _cb(crs, 4, K, f32, FTB),
            _cb(crs, 7, 1, f32, FTB),
            _cb(crs, 9, 2 * T, f32 if out_fp32 else b16, out_tb),
            _cb(crs, 10, 1, b16, BTB),
            _cb(crs, 11, 1, f32, SYNC_PAGE),
            _cb(crs, 12, 1, b16, BTB),
        ]
        if mode == 1:
            cbs.append(_cb(crs, 8, NT, f32, FTB))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in range(2)]
        self._progs[key] = (kernels, cbs, sems)
        return self._progs[key]

    def _alloc(self, shape, dtype):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(shape)), dtype, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
        )

    def plain(self, a, gamma=None, out_dtype=ttnn.bfloat16):
        """a [1, 1, M, hidden] fp32 or bf16 (tile, DRAM); gamma: gamma_tile() or None."""
        M = a.shape[-2]
        assert a.shape[-1] == self.wt * TILE and M % TILE == 0
        a_fp32 = a.dtype == ttnn.float32
        kernels, cbs, sems = self._program(M // TILE, 0, a_fp32, gamma is not None, False, out_dtype == ttnn.float32)
        out = self._alloc(a.shape, out_dtype)
        g_addr = gamma.buffer_address() if gamma is not None else 0
        kernels[0].common_runtime_args = [a.buffer_address(), 0, g_addr]
        kernels[1].common_runtime_args = [0, out.buffer_address()]
        kernels[2].common_runtime_args = [_bits(1.0)]
        pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        io = [a] + ([gamma] if gamma is not None else []) + [out]
        return ttnn.generic_op(io, pd)

    def residual(self, a, x, gamma, scalar=1.0, want_n=True):
        """r = (x + norm(a) * gamma) * scalar (fp32), n = norm(r) (bf16, None if not want_n). a bf16, x fp32."""
        M = a.shape[-2]
        assert a.dtype == ttnn.bfloat16 and x.dtype == ttnn.float32 and tuple(a.shape) == tuple(x.shape)
        kernels, cbs, sems = self._program(M // TILE, 1, False, True, want_n, False)
        r = self._alloc(x.shape, ttnn.float32)
        n = self._alloc(x.shape, ttnn.bfloat16) if want_n else None
        kernels[0].common_runtime_args = [a.buffer_address(), x.buffer_address(), gamma.buffer_address()]
        kernels[1].common_runtime_args = [r.buffer_address(), n.buffer_address() if want_n else 0]
        kernels[2].common_runtime_args = [_bits(scalar)]
        pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        io = [a, x, gamma, r] + ([n] if want_n else [])
        ttnn.generic_op(io, pd)
        return r, n
