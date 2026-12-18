# SPDX-License-Identifier: Apache-2.0
"""Prefill GDN causal conv (4 taps) + SiLU as one program (kernels/prefill_conv.cpp), writing q | k | v bf16.

Replaces the RM concat / 4 x (slice, to_layout, multiply, add) / silu / 3 x (slice, typecast) ttnn sequence.
Rows are shifted inside a tile by exact 0/1 shift-matrix matmuls (x in tf32, ample for the bf16 outputs); taps are
applied on SFPU in fp32.
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_conv.cpp"
GX, GY = 11, 10
NCORES = GX * GY
MAXU = 8
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _core(i):
    return ttnn.CoreCoord(i % GX, i // GX)


class PrefillConv:
    def __init__(self, mesh, nq, nv):
        """nq: column tiles of q (== k), nv: of v (per chip)."""
        self.mesh, self.nq, self.nv = mesh, nq, nv
        self.rep = ttnn.ReplicateTensorToMesh(mesh)
        cst = []
        for d in (1, 2, 3):
            s = torch.zeros(32, 32)
            for i in range(d, 32):
                s[i, i - d] = 1.0
            cst.append(s)
        for d in (1, 2, 3):
            p = torch.zeros(32, 32)
            for i in range(d):
                p[i, 32 + i - d] = 1.0
            cst.append(p)
        self.cst = self._up(torch.cat(cst, 1), BF16)  # [32, 6*32]
        self.C = (2 * nq + nv) * 32
        self.zero_prev = self._up(torch.zeros(1, 1, 32, self.C), FP32)
        self._taps = {}
        self._plan = {}

    def _up(self, t, dtype, layout=TILE):
        return ttnn.from_torch(
            t.contiguous(), dtype=dtype, layout=layout, device=self.mesh, mesh_mapper=self.rep, memory_config=DRAM
        )

    def taps_full(self, key, taps_tile):
        """taps [4, C] fp32 TILE (rows 0..3) -> [4*32, C] fp32 TILE, tile row k = tap k in all rows (cached)."""
        if key not in self._taps:
            r = ttnn.to_layout(taps_tile, RM)
            rows = [ttnn.repeat(ttnn.slice(r, [k, 0], [k + 1, self.C]), ttnn.Shape([32, 1])) for k in range(4)]
            self._taps[key] = ttnn.to_layout(ttnn.concat(rows, dim=0), TILE)
        return self._taps[key]

    def prev_tile(self, prev_rm):
        """[1, 1, 3, C] fp32 RM (oldest first) -> [1, 1, 32, C] fp32 TILE with the rows at 29..31."""
        return ttnn.to_layout(ttnn.pad(prev_rm, [(0, 0), (0, 0), (29, 0), (0, 0)], 0.0), TILE)

    def _units(self, rt):
        if rt not in self._plan:
            ct = 2 * self.nq + self.nv
            nseg = max(1, min(rt, -(-NCORES * 4 // ct)))
            segs = []
            a = 0
            for i in range(nseg):
                b = a + rt // nseg + (1 if i < rt % nseg else 0)
                segs.append((a, b))
                a = b
            units = [(c, a, b) for (a, b) in segs for c in range(ct)]
            per = [units[i::NCORES] for i in range(NCORES)]
            assert max(len(p) for p in per) <= MAXU
            self._plan[rt] = per
        return self._plan[rt]

    def run(self, x, prev, taps):
        """x [1, 1, Tp, W] fp32 TILE (conv channels = columns [0, C)); prev [1, 1, 32, C] fp32 TILE; taps from
        taps_full. Returns q [1,1,Tp,32nq], k, v [1,1,Tp,32nv] bf16 TILE (silu(conv))."""
        Tp = x.shape[-2]
        wt = x.shape[-1] // 32
        per = self._units(Tp // 32)
        cores = [_core(i) for i in range(NCORES)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GY - 1))])
        spec = [
            ("x", FP32, 4096, 2),
            ("xp", FP32, 4096, 2),
            ("tap", FP32, 4096, 4),
            ("cst", BF16, 2048, 6),
            ("o", BF16, 2048, 2),
        ]
        cbs, ids = [], {}
        for i, (n, dt, page, nt) in enumerate(spec):
            ids[n] = i
            f = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
            cbs.append(ttnn.CBDescriptor(total_size=page * nt, core_ranges=crs, format_descriptors=[f]))
        named = [(f"cb_{n}", i) for n, i in ids.items()] + [("wt", wt), ("nq", self.nq), ("nv", self.nv)]
        rta = []
        for i, p in enumerate(per):
            a = [len(p)]
            for u in p:
                a += list(u)
            a += [0] * (1 + 3 * MAXU - len(a))
            rta.append((cores[i], a))
        mk = lambda n: ttnn.empty(
            [1, 1, Tp, 32 * n], dtype=BF16, layout=TILE, device=self.mesh, memory_config=DRAM  # noqa: E731
        )
        q, k, v = mk(self.nq), mk(self.nq), mk(self.nv)
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        ccfg.dst_full_sync_en = True
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[
                x.buffer_address(),
                prev.buffer_address(),
                taps.buffer_address(),
                self.cst.buffer_address(),
            ],
            brisc_common_runtime_args=[q.buffer_address(), k.buffer_address(), v.buffer_address()],
            trisc_common_runtime_args=[],
            trisc_compute_config=ccfg,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rta, brisc_args=rta, trisc_args=rta
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=ukd.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])
        ttnn.generic_op([x, prev, taps, self.cst, q, k, v], prog)
        return q, k, v
