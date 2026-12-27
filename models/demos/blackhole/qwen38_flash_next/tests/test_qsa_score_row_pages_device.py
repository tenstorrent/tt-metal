# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The QSA decode step's score gather: each device's [1, 1, 1, 8192] partial score row gathered as 2 KB pages
(reshape, then all_gather) or as one row page (all_gather alone), then the fused score merge with the position mask.
Both forms must give the same masked row bit for bit on every device; each chain's traced per-call time.

Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block as qb
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.qsa_block import score_merge

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

BLOCKS = 8192
SHORT, LONG, REPS = 10, 60, 5


def _per_call_us(mesh, op) -> float:
    def replay_ms(n):
        op()
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(n):
            op()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times = []
        for _ in range(REPS):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e3)
        ttnn.release_trace(mesh, trace)
        return statistics.median(times)

    return (replay_ms(LONG) - replay_ms(SHORT)) / (LONG - SHORT) * 1e3


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
def test_score_row_pages(mesh_device, monkeypatch):
    mesh = mesh_device
    generator = torch.Generator().manual_seed(1234)
    rows = (torch.randn(4, 1, 1, BLOCKS, generator=generator) * 4).to(torch.bfloat16)
    local = ttnn.from_torch(
        rows,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )

    def gathered(paged_form):
        if paged_form:
            pages = BLOCKS // qsa.SCORE_GATHER_PAGE
            src = ttnn.reshape(local, (1, 1, pages, qsa.SCORE_GATHER_PAGE))
        else:
            src = local
        out = ttnn.all_gather(src, dim=2, cluster_axis=qsa.TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if paged_form:
            ttnn.deallocate(src)
        return out

    for position in (100, 16500):
        host_mask = qsa.emulate_qsa_position_inputs(position, allocated_compressed_blocks=BLOCKS)["indexer_neg_mask"]
        mask = ttnn.from_torch(
            host_mask.reshape(1, 1, 1, BLOCKS).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        results = {}
        for name, paged_form, fill in (("pages", True, "0"), ("row", False, "0"), ("row+fill", False, "1")):
            monkeypatch.setenv(qb.SCORE_MERGE_NOC_FILL_ENV, fill)
            g = gathered(paged_form)
            merged = score_merge(g, mask)
            results[name] = [
                ttnn.to_torch(t).reshape(-1).view(torch.int16).clone() for t in ttnn.get_device_tensors(merged)
            ]
            ttnn.deallocate(g)
            ttnn.deallocate(merged)
        for device, (a, b, c) in enumerate(zip(results["pages"], results["row"], results["row+fill"])):
            assert torch.equal(a, b), f"P={position} device {device}: row-page gather differs from the 2 KB-page gather"
            assert torch.equal(a, c), f"P={position} device {device}: the NoC-filled zero tile changes the merge"
        print(f"RESULT score row pages P={position}: masked row bitwise equal to the 2 KB-page form on every device")
        ttnn.deallocate(mask)

    mask = ttnn.from_torch(
        torch.zeros(1, 1, 1, BLOCKS).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    for _ in range(2):
        for name, paged_form, fill in (("pages", True, "0"), ("row", False, "0"), ("row+fill", False, "1")):
            monkeypatch.setenv(qb.SCORE_MERGE_NOC_FILL_ENV, fill)

            def chain(paged_form=paged_form):
                g = gathered(paged_form)
                ttnn.deallocate(score_merge(g, mask))
                ttnn.deallocate(g)

            print(f"RESULT score gather + merge per call, form {name}: {_per_call_us(mesh, chain):.2f} us")
    ttnn.deallocate(mask)
    ttnn.deallocate(local)
