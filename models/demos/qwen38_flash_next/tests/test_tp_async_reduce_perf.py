# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TEN-52: end-to-end TP reduction latency on Galaxy 8x4."""

import statistics
import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.tp_async_reduce import TPAsyncReducer


@parametrize_galaxy()
@pytest.mark.parametrize("hidden", [128, 1024, 4096])
def test_async_tp_reduce_performance(mesh_device, hidden):
    reducer = TPAsyncReducer(mesh_device, hidden=hidden, tp_axis=1, enabled=True)

    host = torch.randn(8, 4, 1, hidden, dtype=torch.bfloat16)

    partial = ttnn.from_torch(
        host,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=(8, 4)),
    )

    def synchronize():
        # Readback is used as an execution-completion barrier.
        # This measures host-visible latency, not device-only kernel time.
        return None

    def run_sync():
        return ttnn.all_reduce(
            partial,
            cluster_axis=1,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def run_async():
        return reducer.reduce(partial, decode=True)

    def measure(fn, warmup=5, iterations=30):
        for _ in range(warmup):
            out = fn()
            ttnn.to_torch(ttnn.get_device_tensors(out)[0])
            ttnn.deallocate(out)

        timings = []

        for _ in range(iterations):
            start = time.perf_counter()
            out = fn()

            # Ensure execution completes before stopping the timer.
            ttnn.to_torch(ttnn.get_device_tensors(out)[0])

            timings.append((time.perf_counter() - start) * 1000)
            ttnn.deallocate(out)

        return statistics.median(timings)

    sync_ms = measure(run_sync)
    async_ms = measure(run_async)

    speedup = sync_ms / async_ms

    print(
        f"TEN-52 hidden={hidden}: " f"sync={sync_ms:.3f} ms, " f"async={async_ms:.3f} ms, " f"speedup={speedup:.3f}x",
        flush=True,
    )

    ttnn.deallocate(partial)
