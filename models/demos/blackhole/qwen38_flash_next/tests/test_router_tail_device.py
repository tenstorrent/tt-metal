# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The router tail against a CPU reference: experts = a stable descending sort of the logits (exact), weights = softmax
over the selected logits (within one bf16 step), on bf16-valued logits (heavy ties), fp32 logits and repeated maxima,
with fresh inputs and trace reuse."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_replica
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import router_tail

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-die mesh")


def _reference(values: torch.Tensor, k: int = router_tail.TOP_K):
    rows = values.reshape(-1, router_tail.EXPERTS).double()
    order = torch.sort(rows, dim=-1, descending=True, stable=True).indices[:, :k]
    weights = torch.softmax(rows.gather(-1, order), dim=-1)
    return weights, order


def _cases(rows):
    cases = []
    for seed in range(12):
        generator = torch.Generator().manual_seed(1000 + seed)
        cases.append(
            (torch.randn((1, 1, rows, 512), generator=generator) * (0.5 + seed % 4)).to(torch.bfloat16).float()
        )
    generator = torch.Generator().manual_seed(2000)
    cases.append(torch.randn((1, 1, rows, 512), generator=generator))
    repeated = torch.randn((1, 1, rows, 512), generator=generator).to(torch.bfloat16).float()
    repeated[..., 100:116] = 3.0  # sixteen equal maxima: the ten lowest experts among them
    cases.append(repeated)
    return cases


def _check(outputs, values):
    scores, indices = (download_replica(t) for t in outputs)
    weights, order = _reference(values)
    assert torch.equal(indices.reshape(order.shape).long(), order)
    torch.testing.assert_close(scores.reshape(weights.shape).double(), weights, rtol=2**-7, atol=2**-12)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
@pytest.mark.parametrize("rows", [1, 5, 32])
def test_router_tail_matches_reference(mesh_device, rows):
    cached = None
    for values in _cases(rows):
        logits = ttnn.from_torch(
            values,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        outputs = router_tail.router_tail(logits)
        _check(outputs, values)
        current = mesh_device.num_program_cache_entries()
        if cached is not None:
            assert current == cached
        cached = current
        ttnn.deallocate(logits)
        for tensor in outputs:
            ttnn.deallocate(tensor)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
def test_router_tail_trace_reuse_and_bf16_logits(mesh_device):
    generator = torch.Generator().manual_seed(310)
    values = torch.randn((1, 1, 1, 512), generator=generator).to(torch.bfloat16).float()
    for dtype in (ttnn.float32, ttnn.bfloat16):
        logits = ttnn.from_torch(
            values,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        outputs = router_tail.router_tail(logits)
        _check(outputs, values)
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        try:
            router_tail.router_tail_into(logits, *outputs)
        finally:
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        try:
            for _ in range(3):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
                _check(outputs, values)
        finally:
            ttnn.release_trace(mesh_device, trace_id)
        ttnn.deallocate(logits)
        for tensor in outputs:
            ttnn.deallocate(tensor)
