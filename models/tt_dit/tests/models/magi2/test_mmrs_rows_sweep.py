# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Temporary (not for the PR): sweep of the fused matmul + row reduce-scatter (dim=2) config for the MoE sum's shape
(M, K, N) = (14592, 2048, 3072) on the TP axis, lossless (bf16 weight) and LP (bf8 weight), HiFi2 fp32 accumulation.
Each config: one call checked against torch, then the mean wall time of ITERS back-to-back calls (device bound)."""

from __future__ import annotations

import itertools
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2.layers_magi2 import linear_compute
from models.tt_dit.tests.models.magi2.common import GALAXY, mesh_layout
from models.tt_dit.utils.check import assert_quality

M, K, N, ITERS = 14592, 2048, 3072, 30


def configs():
    out = []
    for (gy, workers), (m, k, n), cw, window in itertools.product(
        [(8, 5), (8, 3), (7, 8), (7, 5)],
        [(m, k, n) for m in (4, 6, 8) for k in (4, 8) for n in (4, 8)] + [(6, 4, 16)],
        (1, 2),
        (2, None),
    ):
        if gy == 7 and (k, cw) != (4, 1):
            continue
        if workers == 3 and (window is None or cw == 2):
            continue
        out.append((gy, workers, m, k, n, cw, window))
    return out


@GALAXY
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("precision", ["lossless", "low"])
def test_mmrs_rows_sweep(mesh_device, precision):
    lay = mesh_layout(mesh_device)
    ccl, tp, dram = lay.ccl_manager, lay.tp, ttnn.DRAM_MEMORY_CONFIG
    compute = linear_compute(mesh_device)
    gen = torch.Generator().manual_seed(7)
    x_host = torch.randn(1, 1, M, K, generator=gen).bfloat16()
    w_host = (torch.randn(tp, K, N, generator=gen) / K**0.5).bfloat16()
    x = ttnn.from_torch(x_host, device=mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
    dims = [None, None]
    dims[lay.tp_axis] = 0
    w = ttnn.from_torch(w_host, device=mesh_device, layout=ttnn.TILE_LAYOUT,
                        dtype=ttnn.bfloat16 if precision == "lossless" else ttnn.bfloat8_b,
                        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=dims, mesh_shape=tuple(mesh_device.shape)))  # fmt: skip
    w = ttnn.reshape(w, [K, N])
    ref = (x_host.float()[0, 0] @ w_host.float().sum(0)).view(tp, M // tp, N)

    def run(params):
        l1 = params["mm_window_blocks"] is not None
        mm, out = ttnn.experimental.minimal_matmul_strided_reduce_scatter_async(
            input_tensor=x, weight_tensor=w, dim=2, multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(
                lay.tp_axis), **params, memory_config_mm=ttnn.L1_MEMORY_CONFIG if l1 else dram,
            rs_intermediate_mem_config=dram, rs_output_mem_config=dram, topology=ccl.topology,
            cluster_axis=lay.tp_axis, compute_kernel_config=compute,
            barrier_semaphore=ccl.get_barrier_semaphore(lay.tp_axis), using_persistent_buffers=False,
            dtype=ttnn.bfloat16, mm_progress_counters=ccl.get_mm_progress_counters_buffer(),
            mm_credit_counters=ccl.get_mm_credit_counters_buffer() if l1 else None,
        )  # fmt: skip
        ttnn.deallocate(mm)
        return out

    def timed(fn):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(ITERS):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(mesh_device)
        return (time.perf_counter() - t0) / ITERS * 1e3

    def separate():
        y = lay_matmul(x, w)
        r = ttnn.reduce_scatter(y, 2, cluster_axis=lay.tp_axis, memory_config=dram, num_links=ccl.num_links,
                                topology=ccl.reduce_scatter_topology)  # fmt: skip
        ttnn.deallocate(y)
        return r

    from models.tt_dit.models.transformers.magi2.layers_magi2 import matmul

    def lay_matmul(a, b):
        return matmul(a, b, compute=compute, dtype=ttnn.bfloat16)

    ttnn.deallocate(separate())
    logger.info(f"MMRS SWEEP {precision} separate matmul + reduce_scatter: {timed(separate):.3f} ms")

    def check(params):
        out = run(params)
        got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(
            mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, 1)))  # fmt: skip
        ttnn.deallocate(out)
        assert_quality(ref, got[:, 0].float(), pcc=0.999)  # [tp, M / tp, N] of one SP column

    results = []
    for gy, workers, m, k, n, cw, window in configs():
        sub = (2, 2) if m % 2 == 0 and n % 2 == 0 else (1, 1)
        params = {
            "reduce_scatter_core_grid_offset": ttnn.CoreCoord(0, gy),
            "num_links": ccl.num_links,
            "config": ttnn.MinimalMatmulConfig(M_block_size=m, K_block_size=k, N_block_size=n, subblock_h=sub[0],
                                               subblock_w=sub[1], compute_with_storage_grid_size=ttnn.CoreCoord(12, gy)),  # fmt: skip
            "num_buffers_per_channel": None,
            "chunk_width_in_mm_blocks": cw,
            "num_workers_per_link": workers,
            "mm_window_blocks": window,
        }
        name = f"grid 12x{gy} workers {workers} blocks {m},{k},{n} cw {cw} window {window}"
        try:
            ttnn.deallocate(run(params))
            ms = timed(lambda: run(params))
        except Exception as e:  # noqa: BLE001 -- a config that does not fit is skipped
            logger.info(f"MMRS SWEEP {precision} {name}: FAILED {str(e).splitlines()[0][:160]}")
            continue
        results.append((ms, name, params))
        logger.info(f"MMRS SWEEP {precision} {name}: {ms:.3f} ms")
    results.sort(key=lambda r: r[0])
    for ms, name, params in results[:8]:
        check(params)
        logger.info(f"MMRS SWEEP BEST {precision} {name}: {ms:.3f} ms (checked)")
