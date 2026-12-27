# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The GDN programs whose cores write into peer cores' circular buffers (gdn_step's q/k and o exchanges in the
four-block split, gdn_rows_scan's o-rows exchange) enqueued back to back with no host synchronization, so a core can
start the next program while its peers are still in the previous one (program overlap, more of it with a bigger
kernel-config ring). With the peers-started handshake the results equal the same calls run one at a time."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as rs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES = MESH_SHAPE[1]
CALLS = 8
VERIFY_ROWS = 4


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [DEVICE_PARAMS, {**DEVICE_PARAMS, "worker_l1_size": 1_411_136}],  # default ring, ring + 48 KB
    ids=["ring_default", "ring_plus_48k"],
    indirect=True,
)
def test_peer_writes_back_to_back_equal_one_at_a_time(mesh_device):
    rng = torch.Generator().manual_seed(29)
    owned = []

    def own(tensor):
        owned.append(tensor)
        return tensor

    def bf16(*shape, scale=0.2):
        return (torch.randn(shape, generator=rng) * scale).to(torch.bfloat16)

    try:
        taps = [
            own(upload(mesh_device, bf16(1, 1, 1, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3)) for _ in range(4)
        ]
        dt = own(
            upload(mesh_device, torch.randn(1, 1, 1, DIES * gs.HEADS, generator=rng) * 0.2, ttnn.float32, shard_dim=3)
        )
        na = own(upload(mesh_device, -torch.rand(1, 1, 1, DIES * gs.HEADS, generator=rng), ttnn.float32, shard_dim=3))
        constants = own(gs.constant_tiles(mesh_device, dt, na))
        norm = own(
            upload(
                mesh_device,
                (1.0 + torch.randn(1, 1, 1, gs.HEAD_DIM, generator=rng) * 0.1).to(torch.bfloat16),
                ttnn.bfloat16,
            )
        )

        # gdn_step, one row, the four-block split (q/k and o exchanges)
        state_host = torch.randn(1, DIES * gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05
        state_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 1))
        state_image = ttnn.from_torch(state_host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=state_mapper)
        recurrent = own(upload(mesh_device, state_host, ttnn.float32, shard_dim=1))
        slots = [
            own(upload(mesh_device, bf16(1, 1, 1, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3)) for _ in range(4)
        ]
        projected = own(
            upload(
                mesh_device,
                bf16(1, 1, 1, DIES * gs.PROJECTION_WIDTH),
                ttnn.bfloat16,
                shard_dim=3,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        )
        out = own(fp.allocate((1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device))

        # gdn_rows_scan, VERIFY_ROWS rows, the four-block split (o-rows exchange)
        rows_projected = own(
            upload(mesh_device, bf16(1, 1, 32, DIES * gs.PROJECTION_WIDTH), ttnn.bfloat16, shard_dim=3)
        )
        history = own(upload(mesh_device, bf16(1, 1, 32, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3))
        rows_state = own(
            upload(
                mesh_device,
                torch.randn(1, DIES * gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05,
                ttnn.float32,
                shard_dim=1,
            )
        )
        prefix = own(
            fp.allocate((VERIFY_ROWS, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM), ttnn.float32, ttnn.TILE_LAYOUT, mesh_device)
        )
        rows_out = own(fp.allocate((1, 1, 32, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device))

        def calls(sync_each: bool):
            ttnn.copy_host_to_device_tensor(state_image, recurrent)
            for _ in range(CALLS):
                gs.run(projected, slots[:3], slots[3], taps, constants, norm, recurrent, out, split=gs.SPLIT)
                if sync_each:
                    ttnn.synchronize_device(mesh_device)
                rs.run(rows_projected, history, taps, constants, norm, rows_state, prefix, rows_out, split=rs.SPLIT)
                if sync_each:
                    ttnn.synchronize_device(mesh_device)
            ttnn.synchronize_device(mesh_device)
            return [download_shards(t) for t in (recurrent, out, prefix, rows_out)]

        one_at_a_time = calls(True)
        back_to_back = calls(False)
        for name, a, b in zip(
            ("gdn_step state", "gdn_step out", "rows_scan prefix", "rows_scan out"), one_at_a_time, back_to_back
        ):
            for die, (x, y) in enumerate(zip(a, b)):
                assert torch.equal(x, y), f"{name}, die {die}: back-to-back differs from one at a time"
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
