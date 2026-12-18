# SPDX-License-Identifier: Apache-2.0
"""Prefill MoE combine in one program (kernels/prefill_combine.cpp):
out = sh + sum_k w[:, k] * g[k]  in exact fp32 (bf16 expert rows, fp32 weights), replacing K slice/typecast/
multiply/add programs (or a reduction over K, which ttnn runs slowly). Same precision as the old ttnn loop."""

from __future__ import annotations

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_combine.cpp"
GX, GY = 11, 10
NCORES = GX * GY
CG = 8


def _split(n, parts):
    q, r = divmod(n, parts)
    out, a = [], 0
    for i in range(parts):
        b = a + q + (1 if i < r else 0)
        out.append((a, b))
        a = b
    return out


class PrefillCombine:
    def __init__(self, mesh, k):
        self.mesh, self.k = mesh, k
        self._progs = {}

    def _prog(self, Tp):
        if Tp in self._progs:
            return self._progs[Tp]
        K = self.k
        nunits = (Tp // 32) * (64 // CG)
        ncores = min(NCORES, nunits)
        cores = [ttnn.CoreCoord(i % GX, i // GX) for i in range(ncores)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        spec = [
            ("g", ttnn.bfloat16, 2048, 2 * K),
            ("w", ttnn.float32, 4096, 2 * K),
            ("wr", ttnn.float32, 4096, 1),
            ("sh", ttnn.float32, 4096, 2),
            ("o", ttnn.float32, 4096, 2),
        ]
        cbs, ids = [], {}
        for i, (n, dt, page, nt) in enumerate(spec):
            ids[n] = i
            f = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
            cbs.append(ttnn.CBDescriptor(total_size=page * nt, core_ranges=crs, format_descriptors=[f]))
        named = [(f"cb_{n}", i) for n, i in ids.items()] + [("k", K), ("cg", CG)]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for n in ("w", "sh"):
            modes[ids[n]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        rta = [(cores[i], [a, b]) for i, (a, b) in enumerate(_split(nunits, ncores))]
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[0, 0, 0, Tp // 32],
            brisc_common_runtime_args=[0],
            trisc_common_runtime_args=[],
            trisc_compute_config=ccfg,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rta, brisc_args=rta, trisc_args=rta
            ),
        )
        kr = ukd.get_kernel_descriptors()
        g = kr.groups[0]
        self._progs[Tp] = (list(kr.kernels), cbs, g.ncrisc_kernel_index, g.brisc_kernel_index)
        return self._progs[Tp]

    def run(self, g, w, sh):
        """g [.., K*Tp, 2048] bf16 TILE (k-major), w [1, 1, Tp, 32] fp32 TILE, sh [1, 1, Tp, 2048] fp32 TILE."""
        Tp = sh.shape[-2]
        kernels, cbs, ki_nc, ki_br = self._prog(Tp)
        out = ttnn.empty(
            list(sh.shape),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        kernels[ki_nc].common_runtime_args = [g.buffer_address(), w.buffer_address(), sh.buffer_address(), Tp // 32]
        kernels[ki_br].common_runtime_args = [out.buffer_address()]
        ttnn.generic_op([g, w, sh, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
        return out
