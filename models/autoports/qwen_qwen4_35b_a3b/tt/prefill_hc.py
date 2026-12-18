# SPDX-License-Identifier: Apache-2.0
"""Prefill hyper-connection (HC) as few, large programs (kernels/prefill_hc.cpp + two ttnn matmuls).

One HC boundary (the previous block's combine fused with the next mix), per chip, replicated:
  norm   (custom, 110 cores): h' = h + y * inj (exact fp32, in place in h), xn = rmsnorm_s(h') * (1 + w_s)  (bf16)
  d'     = xn @ Wd'  [Tp, 384] fp32   (Wd' = Wd with the 4 inject columns each repeated over a 32-column tile)
  prod   (custom, 104 cores): g = sigmoid(silu(d'[:, :256] / 4) @ Wu) (matmul into DEST, never stored),
         mixed = mean_s(g_s * xn_s)  bf16 [Tp, 2048]
  inj_s  = 2 sigmoid(d'[:, 256 + 32 s] / 4) is computed from d' by the next combine (norm or combine program).
g is fp32 (DEST); xn bf16, or fp32 with QWEN4_PF_HC_XN32=1; the residual stream h stays exact fp32.
"""

from __future__ import annotations

import os
import struct

import torch

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_hc.cpp"
GX, GY = 11, 10
NCORES = GX * GY
TB = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}
JG = 8  # prod: output column tiles per core group (kernel constant)
BF16, FP32, BFP8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _core(i):
    return ttnn.CoreCoord(i % GX, i // GX)


def _split(n, parts):
    """[0, n) into `parts` contiguous ranges (first ones one longer)."""
    q, r = divmod(n, parts)
    out, a = [], 0
    for i in range(parts):
        b = a + q + (1 if i < r else 0)
        out.append((a, b))
        a = b
    return out


class PrefillHC:
    def __init__(self, mesh, cfg, eps):
        self.mesh, self.cfg, self.eps = mesh, cfg, eps
        self.rep = ttnn.ReplicateTensorToMesh(mesh)
        self.ones = self._up(torch.ones(32, 32), BF16)
        self._progs = {}
        self._hcw = {}
        # precision of the normalized streams xn (bf16 as in the fused decode HC, or fp32)
        self.xn_dt = FP32 if os.environ.get("QWEN4_PF_HC_XN32", "0") == "1" else BF16
        # precision of the squares the norm sums (on the FPU: bf16, or fp32 unpacked as tf32)
        self.sq_dt = FP32 if os.environ.get("QWEN4_PF_HC_SQ32", "0") == "1" else BF16
        # bf16 outputs (xn, gin, mixed) rounded RNE by the SFPU before the pack, as the ttnn chain's typecasts
        self.rne = os.environ.get("QWEN4_PF_HC_RNE", "1") == "1"
        self.cc_mm = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("QWEN4_PF_FIDELITY", "HiFi3")),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def _up(self, t, dtype, layout=TILE):
        return ttnn.from_torch(
            t.contiguous(), dtype=dtype, layout=layout, device=self.mesh, mesh_mapper=self.rep, memory_config=DRAM
        )

    # -- prefill-side HC weights (derived on device once per HC) ------------------------------------------------
    def weights(self, hc):
        key = id(hc)
        if key not in self._hcw:
            c = self.cfg
            H4 = c.hc * c.hidden
            nw_r = ttnn.to_layout(hc.nw, RM)
            row = ttnn.slice(nw_r, [0, 0], [1, H4])
            nwf = ttnn.to_layout(ttnn.repeat(row, ttnn.Shape([32, 1])), TILE)  # [32, 8192] bf16, all rows
            wd = ttnn.to_layout(ttnn.typecast(hc.Wd, BF16), RM)  # [8192, 288]
            main = ttnn.slice(wd, [0, 0], [H4, 256])
            inj = ttnn.slice(wd, [0, 256], [H4, 260])
            injr = ttnn.repeat_interleave(inj, 32, dim=1)  # [8192, 128]
            wdp = ttnn.concat([main, injr], dim=1)
            wdp = ttnn.typecast(ttnn.to_layout(wdp, TILE), BFP8)  # [8192, 384]
            for t in (nw_r, row, wd, main, inj, injr):
                ttnn.deallocate(t)
            self._hcw[key] = (nwf, wdp)
        return self._hcw[key]

    # -- programs --------------------------------------------------------------------------------------------------
    def _prog(self, mode, combine, Tp):
        key = (mode, combine, Tp, self.xn_dt, self.sq_dt, self.rne)
        if key in self._progs:
            return self._progs[key]
        rt = Tp // 32
        if mode == 1:
            per = min(NCORES // (64 // JG), rt)
            ncores = per * (64 // JG)
            ranges = [(jg, a, b) for jg in range(64 // JG) for (a, b) in _split(rt, per)]
        else:
            nunits = rt * 4
            ncores = min(NCORES, nunits)
            ranges = [(a, b, 0) for (a, b) in _split(nunits, ncores)]
        cores = [_core(i) for i in range(ncores)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        cbs = []
        ids = {}

        def cb(name, dt, n):
            idx = len(ids)
            ids[name] = idx
            f = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=TB[dt])
            cbs.append(ttnn.CBDescriptor(total_size=TB[dt] * n, core_ranges=crs, format_descriptors=[f]))

        names = ["h", "y", "inj", "nw", "one", "hp", "ho", "sq", "r", "xn", "wu", "d", "gin", "o"]
        if mode == 1:
            spec = dict(wu=(BFP8, 4 * JG * 8), d=(FP32, 8), gin=(BF16, 8), y=(self.xn_dt, 8), o=(BF16, 2))
        else:
            spec = dict(h=(FP32, 16), ho=(FP32, 16))
            if combine:
                spec.update(y=(FP32, 16), inj=(FP32, 2))
            if mode == 0:
                spec.update(
                    nw=(BF16, 16), one=(BF16, 1), hp=(FP32, 64), sq=(self.sq_dt, 64), r=(FP32, 1), xn=(self.xn_dt, 16)
                )
        for n in names:
            if n in spec:
                cb(n, *spec[n])
        named = [(f"cb_{n}", ids.get(n, 63)) for n in names] + [
            ("mode", mode),
            ("combine", int(combine)),
            ("rne", int(self.rne)),
            ("xnbf", int(self.xn_dt == BF16)),
        ]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for n in ("h", "y", "inj", "hp", "r", "d"):
            if n in ids and spec[n][0] == FP32:
                modes[ids[n]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        ccfg.dst_full_sync_en = mode == 1  # 6 fp32 DEST tiles
        rta = [(cores[i], list(r)) for i, r in enumerate(ranges)]
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[0, 0, 0, 0, 0],
            brisc_common_runtime_args=[0, 0],
            trisc_common_runtime_args=[
                f32_bits(self.eps),
                f32_bits(1.0 / self.cfg.hidden),
                f32_bits(0.25),
                f32_bits(2.0),
            ],
            trisc_compute_config=ccfg,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rta, brisc_args=rta, trisc_args=rta
            ),
        )
        kr = ukd.get_kernel_descriptors()
        kernels = list(kr.kernels)
        # kernel index of each RISC (one group: all cores share the compile-time args)
        g = kr.groups[0]
        self._progs[key] = (kernels, cbs, g.ncrisc_kernel_index, g.brisc_kernel_index)
        return self._progs[key]

    def _run(self, mode, combine, Tp, nc_args, br_args, io):
        kernels, cbs, ki_nc, ki_br = self._prog(mode, combine, Tp)
        kernels[ki_nc].common_runtime_args = nc_args
        kernels[ki_br].common_runtime_args = br_args
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))

    # -- public ------------------------------------------------------------------------------------------------
    def combine(self, h, y, d):
        """h += y * inj (in place, exact fp32); inj from the mix's d."""
        Tp = h.shape[-2]
        self._run(
            2,
            True,
            Tp,
            [h.buffer_address(), y.buffer_address(), d.buffer_address(), 0, 0],
            [h.buffer_address(), 0],
            [y, d, h],
        )
        return h

    def norm(self, h, nwf, y=None, d=None):
        """h (+= y * inj, in place; inj from the previous mix's d) ; returns xn [.., Tp, 8192]."""
        Tp = h.shape[-2]
        xn = ttnn.empty(list(h.shape), dtype=self.xn_dt, layout=TILE, device=self.mesh, memory_config=DRAM)
        comb = y is not None
        nc = [
            h.buffer_address(),
            y.buffer_address() if comb else 0,
            d.buffer_address() if comb else 0,
            nwf.buffer_address(),
            self.ones.buffer_address(),
        ]
        io = [h, nwf, self.ones] + ([y, d] if comb else []) + [xn]
        self._run(0, comb, Tp, nc, [h.buffer_address(), xn.buffer_address()], io)
        return xn

    def prod(self, d, wu, xn):
        Tp = xn.shape[-2]
        shp = list(xn.shape)
        shp[-1] = self.cfg.hidden
        out = ttnn.empty(shp, dtype=BF16, layout=TILE, device=self.mesh, memory_config=DRAM)
        self._run(
            1,
            False,
            Tp,
            [wu.buffer_address(), xn.buffer_address(), d.buffer_address(), 0, 0],
            [0, out.buffer_address()],
            [wu, xn, d, out],
        )
        return out

    def mix(self, hc, h, y=None, d_prev=None, with_inject=True):
        """(optional combine of the previous block: h += y * inj(d_prev)) + mix.
        Returns (mixed bf16 [..,Tp,2048], d fp32 [..,Tp,384] (carries this block's inj) or None)."""
        nwf, wdp = self.weights(hc)
        xn = self.norm(h, nwf, y, d_prev)
        d = ttnn.matmul(xn, wdp, dtype=FP32, memory_config=DRAM, compute_kernel_config=self.cc_mm)  # [..,384]
        mixed = self.prod(d, hc.Wu, xn)
        ttnn.deallocate(xn)
        if not with_inject:
            ttnn.deallocate(d)
            d = None
        return mixed, d
