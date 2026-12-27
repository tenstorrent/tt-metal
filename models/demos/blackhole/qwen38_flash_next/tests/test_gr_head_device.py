# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_head`` (one program, one in-kernel round) against the two-program component read (``gr_recip_last``'s front
+ ``low_rank_gate`` at HiFi2) on the line: block and injection by PCC (the rsqrt moves after the gather: tier 2),
over many back-to-back instances (the sequence flags) and with trace replay."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    download_shards,
    pcc,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import gr
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold, gr_head, gr_read, gr_recip_last

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

BRANCHES, HIDDEN, TP = gr.RESIDUAL_BRANCHES, gr.HIDDEN_SIZE, gr.TP_SIZE
PCC_MIN = 0.999


def _two(residual, gamma, down, up):
    stats, normalized, gathered = gr_recip_last.stats_recip_down_gather(residual, gamma, down)
    block, injection = gr_read.low_rank_gate(gathered, normalized, up, fast=True)
    for tensor in (stats, normalized, gathered):
        ttnn.deallocate(tensor)
    return block, injection


def _check(actual, expected, label):
    for device, (a, e) in enumerate(zip(download_shards(actual), download_shards(expected))):
        a, e = a.float()[..., :1, :], e.float()[..., :1, :]
        assert torch.isfinite(a).all(), f"{label} device {device}: non-finite"
        value = pcc(a, e)
        print(f"PCC {label} device {device}: {value:.6f}")
        assert value >= PCC_MIN, f"{label} device {device}: PCC {value:.6f} < {PCC_MIN}"


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
def test_gr_head_against_two_programs(mesh_device, weight_dtype):
    gr_fold.line_semaphores(mesh_device)
    gr_head.resources(mesh_device)
    for seed in (801, 802, 803):
        rng = torch.Generator().manual_seed(seed)
        owned = []
        try:
            residual = upload(
                mesh_device, torch.randn(1, BRANCHES, 1, HIDDEN, generator=rng), ttnn.bfloat16, shard_dim=3
            )
            scale = (1.0 + 0.1 * torch.randn(1, BRANCHES, 1, HIDDEN, generator=rng)) / BRANCHES
            gamma = upload(mesh_device, scale.expand(-1, -1, ttnn.TILE_SIZE, -1), ttnn.float32, shard_dim=3)
            down_host = 0.02 * torch.randn(1, 1, TP * gr.FLAT_LOCAL_WIDTH, gr.PARTIAL_WIDTH, generator=rng)
            up_host = 0.05 * torch.randn(1, 1, gr.PARTIAL_WIDTH, TP * gr.FLAT_LOCAL_WIDTH, generator=rng)
            down = upload(mesh_device, down_host, weight_dtype, shard_dim=2)
            up = upload(mesh_device, up_host, weight_dtype, shard_dim=3)
            owned += [residual, gamma, down, up]
            expected = _two(residual, gamma, down, up)
            owned.extend(expected)
            # many instances back to back: both landing parities, the arrival counter climbing
            for instance in range(9):
                outputs = gr_head.read_head(residual, gamma, down, up)
                owned.extend(outputs)
            _check(outputs[0], expected[0], f"block seed {seed}")
            _check(outputs[1], expected[1], f"injection seed {seed}")
            trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            try:
                traced = gr_head.read_head(residual, gamma, down, up)
            finally:
                ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
            owned.extend(traced)
            try:
                for _ in range(5):
                    ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
                _check(traced[0], expected[0], f"traced block seed {seed}")
                _check(traced[1], expected[1], f"traced injection seed {seed}")
            finally:
                ttnn.release_trace(mesh_device, trace)
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)
