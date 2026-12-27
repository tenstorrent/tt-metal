# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The row collectives (ttnn/fused/row_ccl) on the four-chip line: the gather's row 0 bitwise against
ttnn.all_gather, the reduce-scatter's row against the fp32 rank-order sum rounded once (within one bf16 step for the
packer's rounding), interleaved calls of both families, then trace replays (the call counters keep running)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    download_shards,
    replay_trace,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

TP = row_ccl.TP_SIZE
SLICE = row_ccl.SLICE_TILES * 32
FULL = TP * SLICE


def _width_sharded(cores_x: int, cores_y: int, width: int):
    return ttnn.create_sharded_memory_config(
        (32, width // (cores_x * cores_y)),
        ttnn.CoreGrid(x=cores_x, y=cores_y),
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _bf16_steps(actual: torch.Tensor, expected: torch.Tensor) -> int:
    a = actual.to(torch.bfloat16).view(torch.int16).to(torch.int64)
    e = expected.to(torch.bfloat16).view(torch.int16).to(torch.int64)
    return int((a - e).abs().max())


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
def test_row_gather_and_reduce_scatter(mesh_device):
    row_ccl.prepare(mesh_device)
    # the mixers' and the dense MoE's shards; the split MoE's L1 interleaved row
    gather_configs = [_width_sharded(8, 1, FULL), _width_sharded(5, 1, FULL), ttnn.L1_MEMORY_CONFIG]
    partial_config = _width_sharded(8, 2, FULL)
    owned = []
    try:
        for seed in (901, 902, 903):
            rng = torch.Generator().manual_seed(seed)
            hidden = torch.randn(1, 1, 1, FULL, generator=rng)
            local = upload(mesh_device, hidden, ttnn.bfloat16, shard_dim=3)
            partials = torch.randn(TP, 1, 1, FULL, generator=rng).to(torch.bfloat16)
            partial = upload(
                mesh_device,
                partials.permute(1, 2, 0, 3).reshape(1, 1, 1, TP * FULL),
                ttnn.bfloat16,
                shard_dim=3,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            partial_l1 = ttnn.to_memory_config(partial, partial_config)
            owned += [local, partial, partial_l1]
            want_rows = []
            for rank in range(TP):
                total = torch.zeros(SLICE, dtype=torch.float32)
                for src in range(TP):
                    total = total + partials[src, 0, 0, rank * SLICE : (rank + 1) * SLICE].float()
                want_rows.append(total)

            def check_gather(out, config):
                want = download_shards(ttnn.all_gather(local, dim=3, cluster_axis=1, memory_config=config))
                for device, got in enumerate(download_shards(out)):
                    assert torch.equal(got[0, 0, 0], want[device][0, 0, 0]), f"gather row, device {device}, seed {seed}"

            def check_reduce_scatter(out):
                for device, got in enumerate(download_shards(out)):
                    steps = _bf16_steps(got[0, 0, 0], want_rows[device])
                    assert steps <= 1, f"reduce-scatter row, device {device}, seed {seed}: {steps} bf16 steps"

            for config in gather_configs:  # the families interleave as in the decode body
                out = row_ccl.row_gather(local, config)
                owned.append(out)
                check_gather(out, config)
                for source in (partial_l1, partial):  # the mixers' L1 partial; the split MoE's DRAM partial
                    summed = row_ccl.row_reduce_scatter(source)
                    owned.append(summed)
                    check_reduce_scatter(summed)

            def run():
                return (row_ccl.row_gather(local, ttnn.L1_MEMORY_CONFIG), row_ccl.row_reduce_scatter(partial))

            def check(outputs):
                check_gather(outputs[0], ttnn.L1_MEMORY_CONFIG)
                check_reduce_scatter(outputs[1])

            replay_trace(mesh_device, run, check, owned)
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
