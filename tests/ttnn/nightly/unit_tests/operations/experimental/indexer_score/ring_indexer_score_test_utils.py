# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared LoudBox ring-of-4 CCL plumbing for the ring-fused indexer_score correctness tests.

Not a test module (no `test_` prefix, nothing collected): it holds the fabric/sub-device/semaphore setup and
the SP-shard / persistent-buffer tensor mappers that `test_ring_indexer_score_dsa.py` reuses, so the ring-4
recipe lives in exactly one place. The 4-chip variant (`test_ring_indexer_score_dsa_4d.py`) opens its mesh
directly and keeps its own copy of `_open_ccl` (no (2,4)->(1,4) submesh carve).
"""

import gc

import torch

import ttnn

from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_score.test_indexer_score import (
    QB_HISTORY,
    QB_SQ,
)

# Ring of 4: open the FULL system mesh, then carve a 1x4 submesh (SP axis = 1).
#
# The parent shape is queried, not hardcoded: fabric only trains against the mesh the control plane
# exposes, so a hardcoded (2, 4) on a bigger box dies in router sync ("Ethernet handshake likely failed")
# before any op runs. Carving the ring out of the real shape works on LoudBox and galaxy alike.
RING = 4


def ring_parent_shape():
    """The system mesh shape, as a (rows, cols) tuple. Total -- a box too small for the ring reports its real
    shape rather than raising, so this is safe in a collection-time `skipif` condition."""
    shape = ttnn._ttnn.multi_device.SystemMeshDescriptor().shape()
    return shape[0], shape[1]


SP_AXIS = 1  # the length-4 axis of the (1, 4) submesh
CHUNK_GLOBAL = RING * QB_SQ  # 2560 global prefill chunk = sp * per-shard slab (chunk_local = QB_SQ)
T = QB_HISTORY + CHUNK_GLOBAL  # 28160 all-gathered keys (880 tiles); 11 global chunks of 2560

DRAM = ttnn.DRAM_MEMORY_CONFIG

# ShardTensor2dMesh dim tuples for the (1, RING) submesh (mesh axis 0 = length 1, axis 1 = SP length RING).
# Input K: replicate on axis 0, shard seq (tensor dim 2) along the SP axis -> each device gets its T/RING slab.
_INPUT_DIMS = (None, 2)
# Persistent AG buffer: full T on every device -> replicate along the SP axis; axis 0 shards the size-1 dim 1.
_BUF_DIMS = (1, None)


def _to_tp_inner_reconstructed(k_natural, *, sp, tp, chunk_local):
    """Pack natural K in the physical order produced by a TP-inner then SP-outer gather."""
    capacity = k_natural.shape[2]
    assert capacity % (sp * tp) == 0
    assert chunk_local % tp == 0
    physical_shard_capacity = capacity // sp
    tp_stripe_capacity = physical_shard_capacity // tp
    stripe_chunk = chunk_local // tp
    assert tp_stripe_capacity % stripe_chunk == 0

    physical_to_logical = []
    for sp_rank in range(sp):
        physical_offset = torch.arange(physical_shard_capacity)
        tp_rank = physical_offset // tp_stripe_capacity
        within_tp = physical_offset % tp_stripe_capacity
        slab = within_tp // stripe_chunk
        within_chunk = within_tp % stripe_chunk
        logical = (slab * sp + sp_rank) * chunk_local + tp_rank * stripe_chunk + within_chunk
        physical_to_logical.append(logical)
    physical_to_logical = torch.cat(physical_to_logical)
    assert torch.equal(torch.sort(physical_to_logical).values, torch.arange(capacity))

    reconstructed = k_natural.clone()
    reconstructed[0, 0] = k_natural[0, 0, physical_to_logical]
    return reconstructed


def _open_ring4_ccl(trace_region_size: int = 0):
    """Open the full system mesh with 2D fabric, carve a 1x4 submesh, load a worker sub-device, make 2 CCL
    semaphores (the two ring directions, as ring_attention_all_gather_async needs). Returns
    (submesh, parent, ccl_semaphores, worker_sub_device_id, stall_group).

    trace_region_size > 0 reserves the DRAM a ttnn trace capture needs (0 = no tracing, the default, so every
    existing caller is unchanged)."""
    rows, cols = ring_parent_shape()
    assert cols >= RING, f"ring-of-4 needs a system mesh with axis-1 >= {RING}; got {rows}x{cols}"
    # An expected error's traceback (expect_error) forms a reference cycle that keeps the previous test's frame, and
    # the mesh objects in it, alive until the cyclic collector runs; the fabric config cannot change while they hold
    # devices open.
    gc.collect()
    ttnn.set_fabric_config(
        ttnn.FabricConfig.FABRIC_2D,
        ttnn.FabricReliabilityMode.STRICT_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
    )
    parent = None
    try:
        parent = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(rows, cols), trace_region_size=trace_region_size)
        submesh = parent.create_submesh(ttnn.MeshShape(1, RING))

        grid = submesh.compute_with_storage_grid_size()
        ccl_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        worker_sub_device = ttnn.SubDevice([ccl_crs])
        worker_sub_device_id = ttnn.SubDeviceId(0)
        stall_group = [worker_sub_device_id]
        mgr = submesh.create_sub_device_manager([worker_sub_device], 0)
        submesh.load_sub_device_manager(mgr)
        submesh.set_sub_device_stall_group(stall_group)

        ccl_semaphores = [ttnn.create_global_semaphore(submesh, ccl_crs, 0) for _ in range(2)]
        return submesh, parent, ccl_semaphores, worker_sub_device_id, stall_group
    except Exception:
        if parent is not None:
            ttnn.close_mesh_device(parent)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        raise


def _close_ring4_ccl(parent, submesh, stall_group):
    try:
        try:
            submesh.reset_sub_device_stall_group()
            submesh.clear_loaded_sub_device_manager()
        finally:
            ttnn.close_mesh_device(parent)
    finally:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _shard_k(submesh, k_host, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        k_host,
        device=submesh,
        layout=ttnn.TILE_LAYOUT,
        dtype=dtype,
        memory_config=DRAM,
        mesh_mapper=ttnn.ShardTensor2dMesh(submesh, mesh_shape=(1, RING), dims=_INPUT_DIMS),
    )


def _persistent_buffer(submesh, fill, dtype=ttnn.bfloat16):
    """Full [1,1,T,D] persistent AG output buffer, replicated across the SP axis. `fill` is the host tensor."""
    return ttnn.from_torch(
        fill,
        device=submesh,
        layout=ttnn.TILE_LAYOUT,
        dtype=dtype,
        memory_config=DRAM,
        mesh_mapper=ttnn.ShardTensor2dMesh(submesh, mesh_shape=(1, RING), dims=_BUF_DIMS),
    )
