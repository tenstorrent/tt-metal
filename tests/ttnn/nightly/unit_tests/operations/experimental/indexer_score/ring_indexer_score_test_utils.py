# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared CCL plumbing and SP x TP helpers for the ring-fused indexer_score correctness tests.

Not a test module (no `test_` prefix, nothing collected): the fabric/sub-device/semaphore setup (ring-of-4
submesh carve and whole-mesh open), the SP-shard / persistent-buffer tensor mappers, and the SP x TP input,
invocation, reference and output helpers that `test_ring_indexer_score_dsa.py` and
`test_ring_indexer_score_dsa_4d.py` share.
"""

import os
from contextlib import contextmanager

import pytest
import torch

import ttnn

from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    STAGE_4X4_RING_RING_TOPOLOGY,
    STAGE_4X4_TOPOLOGY,
    assert_requested_tp_wrap_was_realized,
    mesh_descriptor_topologies,
    torus_x_device_params,
    torus_xy_device_params,
)

from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_score.test_indexer_score import (
    QB_HISTORY,
    QB_SQ,
    _global_inputs,
    indexer_score_dsa_ref,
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


def _make_ccl_context(mesh_device):
    """Create the two ring-direction semaphores on the mesh's worker sub-device."""
    grid = mesh_device.compute_with_storage_grid_size()
    worker_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    worker_subdevice_id = ttnn.SubDeviceId(0)
    manager = mesh_device.create_sub_device_manager([ttnn.SubDevice([worker_cores])], 0)
    mesh_device.load_sub_device_manager(manager)
    mesh_device.set_sub_device_stall_group([worker_subdevice_id])
    semaphores = [ttnn.create_global_semaphore(mesh_device, worker_cores, 0) for _ in range(2)]
    return semaphores, worker_subdevice_id


def _clear_ccl_context(mesh_device):
    mesh_device.reset_sub_device_stall_group()
    mesh_device.clear_loaded_sub_device_manager()


@contextmanager
def ring_ccl(mesh):
    semaphores, subdevice = _make_ccl_context(mesh)
    try:
        yield semaphores, subdevice
    finally:
        _clear_ccl_context(mesh)


STAGE_ROWS = 160  # 2,560 query tokens / 16 chips
STAGE_QUERIES = ((8, ttnn.bfloat16), (32, ttnn.bfloat8_b))


def ring_stage_params(*args):
    """Select the explicit Galaxy descriptor before device open. Both carves have 16 chips."""
    path = os.environ.get("TT_MESH_GRAPH_DESC_PATH")
    try:
        topologies = mesh_descriptor_topologies(path) if path else []
    except AssertionError:  # Other test jobs may use a non-2D descriptor.
        topologies = []
    cases = []
    for name, topology, config in (
        ("line-ring-4x4", STAGE_4X4_TOPOLOGY, torus_x_device_params),
        ("torus-xy-4x4", STAGE_4X4_RING_RING_TOPOLOGY, torus_xy_device_params),
    ):
        params = config(
            fabric_payload_size=7232,
            l1_small_size=12288,
            trace_region_size=8 << 20,
            require_exact_physical_num_devices=True,
        )
        cases.append(
            pytest.param(
                (4, 4),
                params,
                *args,
                id=name,
                marks=pytest.mark.skipif(topologies != [topology], reason=f"requires {topology} Galaxy descriptor"),
            )
        )
    return cases


def stage_score_options(mesh, capacity):
    """One 320-key band spans two 160-token slabs for both query shapes."""
    assert_requested_tp_wrap_was_realized(mesh)
    return dict(
        cluster_axis=None,
        topology=ttnn.Topology.Linear,
        block_cyclic_chunk_local=STAGE_ROWS,
        program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=2 * STAGE_ROWS),
        block_max_output=ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, STAGE_ROWS, capacity // 32]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh,
            ttnn.DRAM_MEMORY_CONFIG,
        ),
    )


def _replicated_u32(submesh, value: int, *, host=False):
    return ttnn.from_torch(
        torch.tensor([[[[value]]]], dtype=torch.int64),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(submesh),
        device=None if host else submesh,
    )


def update_metadata(mesh, *updates):
    for tensor, value in updates:
        ttnn.copy_host_to_device_tensor(_replicated_u32(mesh, value, host=True), tensor)


def check_replay(trace, reference, *updates):
    """A bounded gather leaves the rest of the output unchanged. Compare only the written prefix."""
    update_metadata(trace.mesh_device, *updates)
    trace.replay()
    actual = gather_device_outputs(trace.output)[..., : reference.shape[-1]]
    assert torch.equal(actual, reference), f"replayed metadata {tuple(value for _, value in updates)}"
    return actual


def _open_ring4_ccl(trace_region_size: int = 0):
    """Open the full system mesh with 2D fabric, carve a 1x4 submesh, load a worker sub-device, make 2 CCL
    semaphores (the two ring directions, as ring_attention_all_gather_async needs). Returns
    (submesh, parent, ccl_semaphores, worker_sub_device_id, stall_group).

    trace_region_size > 0 reserves the DRAM a ttnn trace capture needs (0 = no tracing, the default, so every
    existing caller is unchanged)."""
    rows, cols = ring_parent_shape()
    assert cols >= RING, f"ring-of-4 needs a system mesh with axis-1 >= {RING}; got {rows}x{cols}"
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

        semaphores, worker_sub_device_id = _make_ccl_context(submesh)
        stall_group = [worker_sub_device_id]
        return submesh, parent, semaphores, worker_sub_device_id, stall_group
    except Exception:
        if parent is not None:
            ttnn.close_mesh_device(parent)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        raise


def _close_ring4_ccl(parent, submesh, stall_group):
    try:
        try:
            _clear_ccl_context(submesh)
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


def open_mesh_ccl(mesh_shape, *, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY, trace_region_size=0):
    """Open `mesh_shape` directly (no submesh carve) with the requested fabric, load a worker sub-device and make
    2 CCL semaphores (the two ring directions). Returns (mesh, ccl_semaphores, worker_sub_device_id, stall_group)."""
    ttnn.set_fabric_config(
        fabric_config,
        ttnn.FabricReliabilityMode.STRICT_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
    )
    mesh = None
    try:
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*mesh_shape), trace_region_size=trace_region_size)
        semaphores, worker_sub_device_id = _make_ccl_context(mesh)
        stall_group = [worker_sub_device_id]
        return mesh, semaphores, worker_sub_device_id, stall_group
    except Exception:
        if mesh is not None:
            ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        raise


def close_mesh_ccl(mesh):
    try:
        try:
            _clear_ccl_context(mesh)
        finally:
            ttnn.close_mesh_device(mesh)
    finally:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def sptp_inputs(mesh, k_capacity, seed, *, sp, tp, sp_axis, tp_axis, chunk_global, heads=32):
    """SP x TP query shards (SP-sharded, then split over TP) and a TP-inner reconstructed bfp8 K cache.
    Returns (q_host, k_natural, w_host, q_dev, k_local, k_gathered, w_dev)."""
    chunk_local = chunk_global // sp
    q_host, k_natural, w_host = _global_inputs(heads, chunk_global, k_capacity, seed=seed)
    k_reconstructed = _to_tp_inner_reconstructed(k_natural, sp=sp, tp=tp, chunk_local=chunk_local)
    mesh_shape = [0, 0]
    mesh_shape[sp_axis] = sp
    mesh_shape[tp_axis] = tp
    shard_dims = [None, None]
    shard_dims[sp_axis] = 2
    sp_shard = ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh_shape), dims=tuple(shard_dims))

    def put(t, dtype, mapper):
        return ttnn.from_torch(t, device=mesh, layout=ttnn.TILE_LAYOUT, dtype=dtype, mesh_mapper=mapper)

    k_local = put(k_reconstructed, ttnn.bfloat8_b, sp_shard)
    k_gathered = put(torch.zeros_like(k_natural), ttnn.bfloat8_b, ttnn.ReplicateTensorToMesh(mesh))
    q_dev = put(q_host, ttnn.bfloat8_b, sp_shard)
    w_dev = put(w_host, ttnn.bfloat16, sp_shard)
    if tp > 1:
        q_dev = ttnn.mesh_partition(q_dev, dim=2, cluster_axis=tp_axis)
        w_dev = ttnn.mesh_partition(w_dev, dim=2, cluster_axis=tp_axis)
    return q_host, k_natural, w_host, q_dev, k_local, k_gathered, w_dev


def sptp_reference(q_host, k_natural, w_host, chunk_start, *, sp, tp, sp_axis, tp_axis):
    """Per-device reference in row-major mesh order: device (sp_rank, tp_rank) owns query rows
    sp_rank * chunk_local + tp_rank * Sq_dev onward and scores from chunk_start plus that row base."""
    chunk_local = q_host.shape[2] // sp
    q_per_device = chunk_local // tp
    mesh_shape = [0, 0]
    mesh_shape[sp_axis] = sp
    mesh_shape[tp_axis] = tp
    refs = []
    for mesh_row in range(mesh_shape[0]):
        for mesh_col in range(mesh_shape[1]):
            coord = (mesh_row, mesh_col)
            q_start = coord[sp_axis] * chunk_local + coord[tp_axis] * q_per_device
            rows = slice(q_start, q_start + q_per_device)
            refs.append(
                indexer_score_dsa_ref(q_host[:, :, rows, :], k_natural, w_host[:, :, rows, :], chunk_start + q_start)
            )
    return torch.cat(refs, dim=2)


def run_sptp_score(
    semaphores,
    subdevice_id,
    q_dev,
    k_local,
    k_gathered,
    w_dev,
    *,
    chunk_start,
    kv_len,
    tp_sharded,
    sp_axis,
    tp_axis,
    chunk_local,
    k_chunk,
    topology=ttnn.Topology.Linear,
    num_links=1,
):
    """The fused op on an SP x TP mesh: block-cyclic SP K, TP query sub-shard. tp_axis=None runs SP-only (the
    input and reference helpers still take the integer mesh axis of the size-1 TP extent)."""
    return ttnn.experimental.ring_indexer_score_dsa(
        q_dev,
        k_gathered,
        w_dev,
        k_local,
        semaphores,
        cluster_axis=sp_axis,
        topology=topology,
        num_links=num_links,
        ag_sub_device_id=subdevice_id,
        chunk_start_idx=chunk_start,
        kv_len=kv_len,
        seq_subshard_axis=tp_axis,
        block_cyclic_sp_axis=sp_axis,
        block_cyclic_chunk_local=chunk_local,
        block_cyclic_cache_tp_sharded=tp_sharded,
        program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=k_chunk),
    )


def gather_device_outputs(out):
    """Concatenate the per-device outputs along the query rows, in row-major mesh order."""
    return torch.cat([ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(out.cpu())], dim=2)
