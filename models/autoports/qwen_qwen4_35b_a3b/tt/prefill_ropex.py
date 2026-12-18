# SPDX-License-Identifier: Apache-2.0
"""Prefill NeoX RoPE on the first 64 dims as one program (kernels/prefill_ropex.cpp), bit-identical to tt/prefill.py
rope (3 slices, 4 multiplies, subtract, add, concat -> 1 program). One program per (heads, rows, head dim)."""

from __future__ import annotations

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_ropex.cpp"
GX, GY = 11, 10
NCORES = GX * GY
FP32 = ttnn.float32


def _split(n, parts):
    q, r = divmod(n, parts)
    out, a = [], 0
    for i in range(parts):
        b = a + q + (1 if i < r else 0)
        out.append((a, b))
        a = b
    return out


class PrefillRopeX:
    def __init__(self, mesh):
        self.mesh = mesh
        self._progs = {}

    def _prog(self, nh, rt, dt):
        key = (nh, rt, dt)
        if key in self._progs:
            return self._progs[key]
        nunits = nh * rt
        ncores = min(NCORES, nunits)
        cores = [ttnn.CoreCoord(i % GX, i // GX) for i in range(ncores)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        spec = [("x", 2 * dt), ("cs", 4), ("o", 2)]
        cbs, ids = [], {}
        for i, (n, nt) in enumerate(spec):
            ids[n] = i
            f = ttnn.CBFormatDescriptor(buffer_index=i, data_format=FP32, page_size=4096)
            cbs.append(ttnn.CBDescriptor(total_size=4096 * nt, core_ranges=crs, format_descriptors=[f]))
        named = [(f"cb_{n}", i) for n, i in ids.items()] + [("dt", dt), ("rt", rt)]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for n in ("x", "cs"):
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

    def run(self, x, cos, sin):
        """x [1, NH, R, D] fp32 TILE (D >= 64), cos / sin [1, 1, R, 32] fp32 TILE -> rotated x (new tensor)."""
        assert x.dtype == FP32 and cos.dtype == FP32 and sin.dtype == FP32
        nh, R, D = x.shape[-3] if len(x.shape) >= 3 else 1, x.shape[-2], x.shape[-1]
        assert R % 32 == 0 and D % 32 == 0 and D >= 64 and cos.shape[-2] == R
        kernels, cbs, ki_nc, ki_br = self._prog(nh, R // 32, D // 32)
        out = ttnn.empty(
            list(x.shape), dtype=FP32, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        kernels[ki_nc].common_runtime_args = [x.buffer_address(), cos.buffer_address(), sin.buffer_address()]
        kernels[ki_br].common_runtime_args = [out.buffer_address()]
        ttnn.generic_op([x, cos, sin, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
        return out
