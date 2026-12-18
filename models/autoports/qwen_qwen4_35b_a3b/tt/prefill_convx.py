# SPDX-License-Identifier: Apache-2.0
"""Prefill causal depthwise conv (4 taps, dilation 1 or 3) as one program (kernels/prefill_convx.cpp), bit-identical
to tt/prefill.py tconv (RM concat of the state rows, 4 x (row slice, to_layout, multiply), 3 adds): the shifted rows
are built with local L1 copies and the products / sums run on SFPU in fp32 in the same order. One program per
(Tp, row width, channels, dilation)."""

from __future__ import annotations

import torch

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_convx.cpp"
GX, GY = 11, 10
NCORES = GX * GY
MAXU = 8
FP32 = ttnn.float32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _core(i):
    return ttnn.CoreCoord(i % GX, i // GX)


class PrefillConvX:
    def __init__(self, mesh):
        self.mesh = mesh
        self.rep = ttnn.ReplicateTensorToMesh(mesh)
        self._taps, self._plan, self._zero, self._progs = {}, {}, {}, {}

    def _up(self, t, dtype, layout=TILE):
        return ttnn.from_torch(
            t.contiguous(), dtype=dtype, layout=layout, device=self.mesh, mesh_mapper=self.rep, memory_config=DRAM
        )

    def taps_full(self, key, taps):
        """taps: 4 x [1, C] fp32 (tt/prefill.py _rows) -> [4*32, C] fp32 TILE, tile row k = tap k in all 32 rows."""
        if key not in self._taps:
            rows = [
                ttnn.repeat(ttnn.reshape(ttnn.to_layout(w, RM), [1, w.shape[-1]]), ttnn.Shape([32, 1])) for w in taps
            ]
            self._taps[key] = ttnn.to_layout(ttnn.concat(rows, dim=0), TILE)
        return self._taps[key]

    def prev_tile(self, prev_rm, fresh):
        """[1, 1, n, C] fp32 RM state rows (oldest first) -> [1, 1, 32, C] fp32 TILE with the rows at 32-n..31."""
        n, C = prev_rm.shape[-2], prev_rm.shape[-1]
        if fresh:
            if C not in self._zero:
                self._zero[C] = self._up(torch.zeros(1, 1, 32, C), FP32)
            return self._zero[C]
        return ttnn.to_layout(ttnn.pad(prev_rm, [(0, 0), (0, 0), (32 - n, 0), (0, 0)], 0.0), TILE)

    def _units(self, rt, ct):
        key = (rt, ct)
        if key not in self._plan:
            nseg = max(1, min(rt, -(-NCORES * 4 // ct)))
            segs = []
            a = 0
            for i in range(nseg):
                b = a + rt // nseg + (1 if i < rt % nseg else 0)
                segs.append((a, b))
                a = b
            units = [(c, a, b) for (a, b) in segs for c in range(ct)]
            per = [units[i::NCORES] for i in range(NCORES)]
            assert max(len(p) for p in per) <= MAXU, f"conv plan: {max(len(p) for p in per)} units per core"
            self._plan[key] = per
        return self._plan[key]

    def run(self, x, prev, taps, C, dil):
        """x [1, 1, Tp, W] fp32 TILE (channels = columns [0, C)); prev from prev_tile; taps from taps_full.
        Returns the conv (pre-activation) [1, 1, Tp, C] fp32 TILE."""
        Tp = x.shape[-2]
        wt, ct = x.shape[-1] // 32, C // 32
        assert 3 * dil <= 15 and C % 32 == 0
        per = self._units(Tp // 32, ct)
        cores = [_core(i) for i in range(NCORES)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GY - 1))])
        spec = [("x", 2), ("xp", 2), ("tap", 4), ("sh", 6), ("o", 2)]
        cbs, ids = [], {}
        for i, (n, nt) in enumerate(spec):
            ids[n] = i
            f = ttnn.CBFormatDescriptor(buffer_index=i, data_format=FP32, page_size=4096)
            cbs.append(ttnn.CBDescriptor(total_size=4096 * nt, core_ranges=crs, format_descriptors=[f]))
        named = [(f"cb_{n}", i) for n, i in ids.items()] + [("wt", wt), ("ct", ct), ("dil", dil)]
        rta = []
        for i, p in enumerate(per):
            a = [len(p)]
            for u in p:
                a += list(u)
            a += [0] * (1 + 3 * MAXU - len(a))
            rta.append((cores[i], a))
        out = ttnn.empty([1, 1, Tp, C], dtype=FP32, layout=TILE, device=self.mesh, memory_config=DRAM)
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for n in ("x", "sh", "tap"):
            modes[ids[n]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[x.buffer_address(), prev.buffer_address(), taps.buffer_address()],
            brisc_common_runtime_args=[out.buffer_address()],
            trisc_common_runtime_args=[],
            trisc_compute_config=ccfg,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rta, brisc_args=rta, trisc_args=rta
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=ukd.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])
        ttnn.generic_op([x, prev, taps, out], prog)
        return out
