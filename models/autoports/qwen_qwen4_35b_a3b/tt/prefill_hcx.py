# SPDX-License-Identifier: Apache-2.0
"""Prefill hyper-connection elementwise stages as one program each (kernels/prefill_hcx.cpp), bit-identical to the
ttnn chains of tt/prefill.py they replace (same fp32 SFPU operations in the same order):
  combine(h, y, inj): h_s + y * inj[:, s] for the 4 streams     (to_layout, 4 x (2 slice, to_layout, mul, add), concat)
  prod(gu, xn):       mean_s(gu_s * xn_s), sum order ((0+1)+2)+3 (mul, 4 slices, 3 adds, scalar mul)
One program per (mode, Tp)."""

from __future__ import annotations

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_hcx.cpp"
GX, GY = 11, 10
NCORES = GX * GY
CG = 8
NS, NT = 4, 64


def _split(n, parts):
    q, r = divmod(n, parts)
    out, a = [], 0
    for i in range(parts):
        b = a + q + (1 if i < r else 0)
        out.append((a, b))
        a = b
    return out


class PrefillHCX:
    def __init__(self, mesh):
        self.mesh = mesh
        self._progs = {}

    def _prog(self, mode, Tp):
        key = (mode, Tp)
        if key in self._progs:
            return self._progs[key]
        nout = NS * NT if mode == 0 else NT
        nunits = (Tp // 32) * (nout // CG)
        ncores = min(NCORES, nunits)
        cores = [ttnn.CoreCoord(i % GX, i // GX) for i in range(ncores)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        na = 2 if mode == 0 else 2 * NS
        spec = [("a", na), ("b", na), ("w", NS), ("wr", 1), ("o", 2)]
        cbs, ids = [], {}
        for i, (n, nt) in enumerate(spec):
            ids[n] = i
            f = ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096)
            cbs.append(ttnn.CBDescriptor(total_size=4096 * nt, core_ranges=crs, format_descriptors=[f]))
        named = [(f"cb_{n}", i) for n, i in ids.items()] + [("mode", mode), ("cg", CG)]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for n in ("a", "b", "w"):
            modes[ids[n]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        rta = [(cores[i], [a, b]) for i, (a, b) in enumerate(_split(nunits, ncores))]
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[0, 0, 0],
            brisc_common_runtime_args=[0],
            trisc_common_runtime_args=[],
            trisc_compute_config=ccfg,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rta, brisc_args=rta, trisc_args=rta
            ),
        )
        kr = ukd.get_kernel_descriptors()
        g = kr.groups[0]
        self._progs[key] = (list(kr.kernels), cbs, g.ncrisc_kernel_index, g.brisc_kernel_index)
        return self._progs[key]

    def _run(self, mode, a, b, w, out_w):
        Tp = a.shape[-2]
        kernels, cbs, ki_nc, ki_br = self._prog(mode, Tp)
        shp = list(a.shape)
        shp[-1] = out_w
        out = ttnn.empty(
            shp, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        kernels[ki_nc].common_runtime_args = [
            a.buffer_address(),
            b.buffer_address(),
            w.buffer_address() if w is not None else 0,
        ]
        kernels[ki_br].common_runtime_args = [out.buffer_address()]
        io = [a, b] + ([w] if w is not None else []) + [out]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
        return out

    def combine(self, h, y, inj):
        """h [.., Tp, 4H] fp32, y [.., Tp, H] fp32, inj [.., Tp, 32] fp32 (columns 0..3) -> new [.., Tp, 4H]."""
        assert h.dtype == y.dtype == inj.dtype == ttnn.float32
        return self._run(0, h, y, inj, h.shape[-1])

    def prod(self, gu, xn):
        """gu, xn [.., Tp, 4H] fp32 -> mean over streams of gu * xn [.., Tp, H] fp32."""
        assert gu.dtype == xn.dtype == ttnn.float32
        return self._run(1, gu, xn, None, xn.shape[-1] // NS)
