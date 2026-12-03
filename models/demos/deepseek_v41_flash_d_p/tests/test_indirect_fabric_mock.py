# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""G0m (simulated Galaxy) of the fabric ops' indirect paths (pone perf-trace Blocker 1): SnapshotSend.call_ind and
WindowSend.fused_ind built (validation, the indirect defines / CB / appended args, JIT compile of every kernel) and
enqueued on P's mesh setup (4x8 FABRIC_1D_RING, payload 5184, l1_small 20480), next to their direct paths. No values
are checked here: the device check re-runs the original tests through tests/indirect_route.py (KERN_IND_ROUTE)."""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v41_flash_d_p.tt import indirect as IND

WORDS, W, RING = 64, 128, 192


def _router(payload=5184):
    rc = ttnn._ttnn.fabric.FabricRouterConfig()
    rc.max_packet_payload_size_bytes = payload
    return rc


_PARAMS = [
    {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "fabric_router_config": _router(), "l1_small_size": 20480}
]


def _sharded(mesh, rows):
    R, C = tuple(mesh.shape)
    return ttnn.from_torch(
        torch.zeros(R, C, rows, 512, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(0, 1)),
    )


def _table(mesh):
    return ttnn.from_torch(
        torch.zeros(1, WORDS, dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


@pytest.mark.parametrize("device_params", _PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
def test_window_send_fused_ind_builds(mesh_device):
    from models.demos.deepseek_v41_flash_d_p.tt.window_send import RING_PIECES, WindowSend

    mesh = mesh_device
    IND.set_table(mesh, _table(mesh))
    q_rows = 5120 // mesh.get_num_devices()
    send = WindowSend(mesh, W + q_rows, 1024, W, copy_cores=1)
    region, tail, rows, ring = (
        _sharded(mesh, W + q_rows),
        _sharded(mesh, W),
        _sharded(mesh, q_rows),
        _sharded(mesh, RING),
    )
    send.fused(region, tail, rows, ring, [(0, 128, 32), (32, 160, 32)])  # (direct, as before)
    words = [IND.Ind(j) for j in range(3 * RING_PIECES)]
    send.fused_ind(region, tail, rows, ring, [tuple(words[3 * p : 3 * p + 3]) for p in range(RING_PIECES)])
    ttnn.synchronize_device(mesh)
    logger.info(f"KERN_G0M BUILD_OK WindowSend.fused_ind ({send._fipp.patch_count} patched slots)")


@pytest.mark.parametrize("device_params", _PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
def test_snapshot_send_call_ind_builds(mesh_device):
    from models.demos.deepseek_v41_flash_d_p.tt.snapshot_send import BLOCKS, BROWS, SnapshotSend

    mesh = mesh_device
    IND.set_table(mesh, _table(mesh))
    snap = SnapshotSend(mesh)
    ring = _sharded(mesh, RING)
    R, C = tuple(mesh.shape)
    slab = ttnn.from_torch(
        torch.zeros(R * C * 3, 1, BLOCKS * BROWS, 512, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(0, None)),
    )
    blocks = [("local", 0), ("local", 32), ("zero", 0), ("zero", 0)]
    snap._call_dyn(ring, slab, 128, blocks)  # (direct, as before)
    rrp, cp = snap.packed(blocks)
    snap.call_ind(ring, slab, IND.Ind(0, mul=0, add=128), IND.const(rrp), IND.const(cp))
    ttnn.synchronize_device(mesh)
    logger.info("KERN_G0M BUILD_OK SnapshotSend.call_ind")
