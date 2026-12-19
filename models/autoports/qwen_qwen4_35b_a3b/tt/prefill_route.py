# SPDX-License-Identifier: Apache-2.0
"""Prefill MoE route layout on the device (kernels/prefill_route.cpp): gi (token of each expert-grouped row), inv
(row of each (token, slot)) and the per-core item table of tt/prefill_moe.py, from the top-k ids on the device.
No routing readback: the prefill keeps no host decision between layers. One program per Tp."""

from __future__ import annotations

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_route.cpp"
IW = 128  # words per item-table row (1 + 3 * MAXI <= IW)


class PrefillRoute:
    def __init__(self, mesh, n_experts, topk, ncores, maxi, mt):
        assert 1 + 3 * maxi <= IW
        self.mesh, self.E, self.K, self.NC, self.MAXI, self.MT = mesh, n_experts, topk, ncores, maxi, mt
        self._progs = {}

    def _empty(self, shape):
        return ttnn.empty(
            list(shape),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _prog(self, Tp, R, src=0):
        key = (Tp, R, src)
        if key in self._progs:
            return self._progs[key]
        E, K, NC = self.E, self.K, self.NC
        # every item holds >= 1 row tile and a core gets more than MAXI items only if the items outnumber
        # NC * MAXI (longest-first assignment): bound the item count by the row tiles
        assert R // 32 <= NC * (self.MAXI - 2), f"R={R}: up to {R // 32} items, {NC} cores x {self.MAXI}"
        core = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        spec = [
            ("ids", Tp * K * 4 if src == 0 else Tp * 32),
            ("gi", R * 4),
            ("inv", Tp * K * 4),
            ("it", NC * IW * 4),
            ("scr", (2 * E + NC + 3 * (R // 32)) * 4),
        ]
        cbs, named = [], []
        for i, (n, size) in enumerate(spec):
            size = (size + 63) // 64 * 64
            f = ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=size)
            cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=crs, format_descriptors=[f]))
            named.append((f"cb_{n}", i))
        named += [
            ("e", E),
            ("k", K),
            ("tp", Tp),
            ("r", R),
            ("nc", NC),
            ("iw", IW),
            ("maxi", self.MAXI),
            ("mt", self.MT),
            ("src", src),
        ]
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[0, 0, 0, 0],
            brisc_common_runtime_args=[],
            trisc_common_runtime_args=[],
        )
        kr = ukd.get_kernel_descriptors()
        self._progs[key] = (list(kr.kernels), cbs, kr.groups[0].ncrisc_kernel_index)
        return self._progs[key]

    def run(self, ids, Tp, R):
        """ids [1, Tp*K] uint32 ROW_MAJOR, or the top-k indices [1, 1, Tp, K] uint16 TILE (read in the kernel)
        -> (gi [R/32, 32], inv [1, K*Tp], items [NC, IW]) uint32 ROW_MAJOR."""
        src = int(ids.layout == ttnn.TILE_LAYOUT)
        if src:
            assert ids.dtype == ttnn.uint16 and list(ids.shape)[-2:] == [Tp, self.K] and self.K <= 16, (
                ids.dtype,
                ids.shape,
            )
        kernels, cbs, ki = self._prog(Tp, R, src)
        gi = self._empty([R // 32, 32])
        inv = self._empty([1, self.K * Tp])
        items = self._empty([self.NC, IW])
        kernels[ki].common_runtime_args = [
            ids.buffer_address(),
            gi.buffer_address(),
            inv.buffer_address(),
            items.buffer_address(),
        ]
        ttnn.generic_op([ids, gi, inv, items], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
        return gi, inv, items
