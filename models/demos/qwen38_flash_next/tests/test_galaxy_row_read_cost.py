# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic (Galaxy, ~1 min): the host cost of a row-replicated id read (Qwen38FlashNextModel._row_chips_host) as
one read of the whole mesh tensor (row_read_mesh) vs one blocking read per mesh row (8 reads), at the sizes the steps
read: a plain decode step's ids ([1, cols] uint32 per chip), a k = 3 verify step's picks + drafts ([2, 4 * cols]) and a
Gumbel-coupled step's read-back ([1, 3 * 4 * cols]). The 48-layer plain step's read_back went 1.74 -> 4.86 ms when
the per-row reads came in (2026-11-27, replay unchanged); this times the read alone. Asserts both paths read the same
values; prints ROW_READ <case> mesh <ms> per_row <ms>."""

import time
from types import SimpleNamespace

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

REPEATS = 50


@parametrize_galaxy()
def test_row_read_cost_galaxy(mesh_device):
    rows, cols = mesh_device.shape
    cases = {"plain ids": (1, cols), "verify picks + drafts": (2, 4 * cols), "coupled read-back": (1, 3 * 4 * cols)}
    for name, shape in cases.items():
        values = torch.arange(rows * shape[0] * shape[1], dtype=torch.int32).reshape(rows, *shape)
        t = ttnn.from_torch(
            values.reshape(1, rows * shape[0], shape[1]),  # dim 1 split over the mesh rows, replicated over columns
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(1, None)),
        )
        ms, got = {}, {}
        for mesh_read in (True, False):
            model = SimpleNamespace(rows=rows, cols=cols, row_reads_one_chip=True, row_read_mesh=mesh_read)
            got[mesh_read] = Qwen38FlashNextModel._row_chips_host(model, t)  # warm
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            for _ in range(REPEATS):
                Qwen38FlashNextModel._row_chips_host(model, t)
            ms[mesh_read] = 1e3 * (time.perf_counter() - t0) / REPEATS
        assert torch.equal(got[True], got[False]), f"{name}: the two reads differ"
        print(f"ROW_READ {name} {tuple(shape)}: mesh {ms[True]:.3f} ms, per_row {ms[False]:.3f} ms")
        ttnn.deallocate(t)
