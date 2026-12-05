# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# PROVENANCE: the kernel ``kernels/local_routed_gather.cpp`` is a VERBATIM copy (sha256 cca479ab3d65...c012) of
# models/demos/gemma4/custom_ops/local_routed_gather/kernels/local_routed_gather.cpp (main 4ce3c493b43, gemma4 team); this wrapper is
# that team's ``op.py`` with the gemma4 grid helper replaced by the device's compute grid.  No sync code was written for Qwen4.

"""K1-MOE (b2-moeblock): device-side packing of the unified MoE path, ONE program (no host D2H, no H2D, traceable).

From the router's top-k ``(ids uint16 TILE, scores bf16 TILE)`` and the chunk's rows ``x`` (bf16 ROW_MAJOR) this chip's cores lay the
(token, slot) pairs routed to ITS 64 experts out expert-major (tile-aligned regions in local-expert order, tokens ascending inside a
region) and write what the next two ops read:

    buffer     [M, H] bf16 RM     expert j's rows at [offsets[g_j], + counts[g_j]) -> ``unified_routed_expert_moe`` dispatched_buffer
    counts     [1, E] uint32 RM   per GLOBAL expert id (0 for another chip's experts)
    offsets    [1, E] uint32 RM   ditto
    row_index  [1,1,T,K] uint32   buffer row of every local (token, slot); SKIP_ROW elsewhere  -> ``post_combine_reduce`` combine_row_index
    weights    [1,1,T,K] bf16     the slot's score on local slots, 0 elsewhere                  -> ``post_combine_reduce`` weights

``M = T*K + 32*E_loc`` (the drop-free bound), so every shape is static: a call is trace-safe.  The cores split the tokens in 32-token units,
count per local expert, send the counts to core 0 (semaphore + L1 write), which lays out the regions and sends every core its first row per
expert (L1 write + semaphore); the semaphore is reset after use.  See the kernel header for the full contract.
"""

from pathlib import Path

import torch

import ttnn

KERNEL = str(Path(__file__).resolve().parent / "kernels" / "local_routed_gather.cpp")
TILE = 32


def _up64(v: int) -> int:
    return -(-int(v) // 64) * 64


class LocalRoutedGather:
    SEM = 0
    MAX_CORES = 64  # the leader's per-core count / base tables and its runtime args (two NoC coords per core)
    MAX_LOCAL_EXPERTS = 64  # the kernel's (local expert << 16 | rank) pair codes
    MAX_EXPERTS = 256  # the kernel's one-byte global id -> local slot table
    NR = 8  # tokens per copy batch (NR hidden rows staged)
    SKIP_ROW = 0xFFFFFFFF  # post_combine_reduce's default skip row: never read

    @staticmethod
    def capacity(T: int, K: int, E_loc: int) -> int:
        """Buffer rows ``M``: every token's K slots on this chip plus one tile of region alignment per local expert."""
        return int(T) * int(K) + TILE * int(E_loc)

    @classmethod
    def supports(cls, E: int, E_loc: int, K: int, H: int) -> bool:
        E, E_loc, K, H = int(E), int(E_loc), int(K), int(H)
        return (
            0 < E <= cls.MAX_EXPERTS
            and 0 < E_loc <= min(E, cls.MAX_LOCAL_EXPERTS)
            and 1 <= K <= 16
            and (2 * H) % 64 == 0
        )

    @classmethod
    def plan_units(cls, T: int, grid_cores: int):
        """``(n_cores, starts, counts)``: the ``T / 32`` token units dealt contiguously over ``min(units, grid, MAX_CORES)`` cores."""
        assert T % TILE == 0 and T > 0, T
        units = T // TILE
        n = max(1, min(units, int(grid_cores), cls.MAX_CORES))
        q, r = divmod(units, n)
        counts = [q + (1 if i < r else 0) for i in range(n)]
        starts = [sum(counts[:i]) for i in range(n)]
        return n, starts, counts

    @staticmethod
    def golden(ids: torch.Tensor, values: torch.Tensor, idx, E: int):
        """torch reference of one chip. ``ids`` / ``values`` [T, K] -> (rows {row: token}, counts [E], offsets [E], row_index [T, K]
        (SKIP_ROW off-chip), weights [T, K]).  An expert's region holds its tokens in ascending order; regions tile-aligned in local order.
        """
        T, K = ids.shape
        counts, offsets = torch.zeros(E, dtype=torch.int64), torch.zeros(E, dtype=torch.int64)
        row_index = torch.full((T, K), LocalRoutedGather.SKIP_ROW, dtype=torch.int64)
        weights = torch.zeros(T, K, dtype=values.dtype)
        rows = {}
        run = 0
        for g in [int(v) for v in idx]:
            hits = (ids == g).nonzero().tolist()  # (t, k) in token order
            counts[g], offsets[g] = len(hits), run
            for i, (t, k) in enumerate(hits):
                row_index[t, k] = run + i
                weights[t, k] = values[t, k]
                rows[run + i] = t
            run += (len(hits) + TILE - 1) // TILE * TILE
        return rows, counts, offsets, row_index, weights

    def __init__(self, T: int, E: int, E_loc: int, K: int, H: int):
        assert T % TILE == 0 and T > 0, T
        assert self.supports(E, E_loc, K, H), f"unsupported expert layout E {E} E_loc {E_loc} K {K} H {H}"
        self.T, self.E, self.E_loc, self.K, self.H = T, E, E_loc, K, H
        self.M = self.capacity(T, K, E_loc)

    def op(self, hidden: ttnn.Tensor, ids: ttnn.Tensor, values: ttnn.Tensor, idx: ttnn.Tensor):
        T, E, E_loc, K, H, M = self.T, self.E, self.E_loc, self.K, self.H, self.M
        T_real = int(hidden.shape[-2])
        assert 0 < T_real <= T, f"{T_real} rows on a {T}-row gather"
        assert hidden.layout == ttnn.ROW_MAJOR_LAYOUT and hidden.dtype == ttnn.bfloat16, "hidden: bf16 ROW_MAJOR"
        assert [int(v) for v in hidden.shape][-2:] == [T_real, H], f"hidden {hidden.shape} != [.., {T_real}, {H}]"
        for t, name, dt in ((ids, "ids", ttnn.uint16), (values, "values", ttnn.bfloat16)):
            assert t.layout == ttnn.TILE_LAYOUT and t.dtype == dt, f"{name}: {dt} TILE, got {t.dtype} {t.layout}"
            assert [int(v) for v in t.shape][-2:] == [T_real, K], f"{name} {t.shape} != [.., {T_real}, {K}]"
        assert (
            idx.layout == ttnn.ROW_MAJOR_LAYOUT and idx.dtype == ttnn.uint32 and int(idx.shape[-1]) == E_loc
        ), idx.shape
        device = hidden.device()
        dram = ttnn.DRAM_MEMORY_CONFIG
        rm = ttnn.ROW_MAJOR_LAYOUT
        buffer = ttnn.allocate_tensor_on_device(ttnn.Shape([M, H]), ttnn.bfloat16, rm, device, dram)
        counts = ttnn.allocate_tensor_on_device(ttnn.Shape([1, E]), ttnn.uint32, rm, device, dram)
        offsets = ttnn.allocate_tensor_on_device(ttnn.Shape([1, E]), ttnn.uint32, rm, device, dram)
        row_index = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, K]), ttnn.uint32, rm, device, dram)
        weights = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, K]), ttnn.bfloat16, rm, device, dram)
        g = device.compute_with_storage_grid_size()
        gx, gy = int(g.x), int(g.y)
        n, starts, unit_counts = self.plan_units(T, gx * gy)
        cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n)]
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        noc = [device.worker_core_from_logical_core(c) for c in cores]
        units_max = max(unit_counts)
        ri_page, w_page = row_index.buffer_aligned_page_size(), weights.buffer_aligned_page_size()
        vec_page = counts.buffer_aligned_page_size()
        assert offsets.buffer_aligned_page_size() == vec_page
        cnt_bytes = _up64(E_loc * 4)
        scratch = (
            256
            + _up64(E_loc * 4)
            + 2 * units_max * 2048
            + _up64(units_max * TILE * K * 4)
            + 2 * cnt_bytes
            + 2 * n * cnt_bytes
            + 2 * _up64(vec_page)
            + self.NR * (_up64(ri_page) + _up64(w_page) + _up64(2 * H))
        )  # the kernel's scratch layout (64-aligned regions)
        cbs = [
            ttnn.CBDescriptor(
                total_size=scratch,
                core_ranges=core_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)
                ],
            )
        ]
        ct = [0, E, E_loc, K, T, H, M, n, units_max, self.SEM, noc[0].x, noc[0].y, self.NR]
        ct += [ri_page, w_page, vec_page, self.SKIP_ROW]
        tensors = [hidden, ids, values, idx, buffer, counts, offsets, row_index, weights]
        for t in tensors:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        coords = []
        for c in noc:
            coords += [c.x, c.y]
        addrs = [t.buffer_address() for t in tensors]
        rt = ttnn.RuntimeArgs()
        for i, core in enumerate(cores):
            rt[core.x][core.y] = addrs + [i, starts[i], unit_counts[i], T_real] + (coords if i == 0 else [])
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                core_ranges=core_set,
                compile_time_args=ct,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            )
        ]
        sems = [ttnn.SemaphoreDescriptor(self.SEM, ttnn.CoreType.WORKER, core_set, 0)]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        ttnn.generic_op(tensors, program)
        return buffer, counts, offsets, row_index, weights
