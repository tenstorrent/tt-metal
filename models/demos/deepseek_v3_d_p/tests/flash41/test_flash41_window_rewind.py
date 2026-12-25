# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Full-mesh window gather across slot switches and device-selected rewinds."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_config import FlashConfig
from models.demos.deepseek_v3_d_p.tests.measure.trace import recorded_call
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.attention import Window
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import DEPTH, SlotStorage
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_device_params


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        moe_block_device_params(
            FlashConfig,
            dict(trace_region_size=64 << 20, l1_small_size=24576, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY),
            moe_impl="block",
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize(("slots", "layer"), [(1, 0), (2, 0), (2, 2)])
def test_window_rewind(mesh_device, slots, layer, expect_error):
    mesh = mesh_device
    window = Window(SlotStorage(mesh, slots, 3 * 5120), layer)
    replicas = ttnn.ReplicateTensorToMesh(mesh)
    shard = ttnn.ShardTensorToMesh(mesh, dim=2)
    rows = torch.arange(5120)[:, None]
    channels = torch.arange(512)
    data = [((rows * 17 + channels * 3 + i) % 251).bfloat16().reshape(1, 1, 5120, 512) for i in (5, 113)]
    payloads = [ttnn.from_torch(x, mesh_mapper=shard) for x in data]
    local = ttnn.to_device(payloads[0], mesh)
    expected = torch.full((slots, DEPTH, 512), -19, dtype=torch.bfloat16)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(expected.reshape(1, 1, -1, 512), mesh_mapper=replicas), window.cache
    )

    def record(slot, start, end):
        return ttnn.from_torch(
            torch.tensor([slot, start, end]).reshape(1, 1, 1, 3), dtype=ttnn.uint32, mesh_mapper=replicas
        )

    meta = ttnn.to_device(record(0, 0, 5120), mesh)
    if slots == 1 and layer == 0:
        different_records = torch.arange(32 * 3).reshape(1, 1, 32, 3)
        sharded_meta = ttnn.from_torch(different_records, dtype=ttnn.uint32, device=mesh, mesh_mapper=shard)
        with expect_error(RuntimeError, "replicated placement"):
            window.transfer.land(local, sharded_meta, window.cache, window.indices)
    window(local, meta)
    with recorded_call(mesh, window, local, meta) as (trace, _):
        for n, (slot, start, end) in enumerate(
            ((0, 0, 5120), (1, 0, 2536), (0, 5120, 10240), (1, 2471, 5750), (0, 5152, 5220), (1, 5696, 5702))
        ):
            slot %= slots
            valid_end = end // 64 * 64
            valid = max(0, valid_end - start)
            expected[slot, torch.arange(start, start + valid) % DEPTH] = data[n % 2].reshape(5120, 512)[:valid]
            ttnn.copy_host_to_device_tensor(record(slot, start, end), meta)
            ttnn.copy_host_to_device_tensor(payloads[n % 2], local)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            caches = ttnn.get_device_tensors(ttnn.from_device(window.cache))
            assert len(caches) == 32
            for rank, cache in enumerate(caches):
                assert torch.equal(
                    ttnn.to_torch(cache).reshape_as(expected).view(torch.int16), expected.view(torch.int16)
                ), (n, rank)
            if window.indices is None:
                assert layer >= 2
                continue
            indices = ttnn.get_device_tensors(ttnn.from_device(window.indices))
            assert len(indices) == 32
            k = torch.arange(128)
            for rank, ids in enumerate(indices):
                pos = (start + rank * 160 + torch.arange(160))[:, None]
                count = torch.where(pos < valid_end, (pos + 1).clamp_max(128), 1)
                first = torch.where(pos < valid_end, pos + 1 - count, start)
                want = torch.where(k < count, slot * DEPTH + (first + k) % DEPTH, 2**32 - 1)
                assert torch.equal(ttnn.to_torch(ids).long().reshape_as(want) & 0xFFFFFFFF, want), (n, rank)
