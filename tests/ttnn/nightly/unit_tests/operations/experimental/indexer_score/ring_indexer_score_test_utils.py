# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared CCL plumbing and SP x TP helpers for the ring-fused indexer_score correctness tests.

Not a test module (no `test_` prefix, nothing collected): the fabric/sub-device/semaphore setup (ring-of-4
submesh carve and whole-mesh open), the SP-shard / persistent-buffer tensor mappers, and the SP x TP input,
invocation, reference and output helpers that `test_ring_indexer_score_dsa.py` and
`test_ring_indexer_score_dsa_4d.py` share.
"""

from contextlib import ExitStack

import torch

import ttnn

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
        grid = mesh.compute_with_storage_grid_size()
        ccl_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        worker_sub_device = ttnn.SubDevice([ccl_crs])
        worker_sub_device_id = ttnn.SubDeviceId(0)
        stall_group = [worker_sub_device_id]
        manager = mesh.create_sub_device_manager([worker_sub_device], 0)
        mesh.load_sub_device_manager(manager)
        mesh.set_sub_device_stall_group(stall_group)
        semaphores = [ttnn.create_global_semaphore(mesh, ccl_crs, 0) for _ in range(2)]
        return mesh, semaphores, worker_sub_device_id, stall_group
    except Exception:
        if mesh is not None:
            ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        raise


def close_mesh_ccl(mesh):
    try:
        try:
            mesh.reset_sub_device_stall_group()
            mesh.clear_loaded_sub_device_manager()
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


def _full_mesh_inputs(mesh, q_g, w_g, k_host, *, k_dtype=ttnn.bfloat16):
    """Canonical flat row-major sequence shards plus a complete-mesh replicated gather scratch."""
    shard = ttnn.ShardTensorToMesh(mesh, dim=2)
    q_dev = ttnn.from_torch(q_g, device=mesh, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=shard)
    w_dev = ttnn.from_torch(w_g, device=mesh, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=shard)
    k_local = ttnn.from_torch(k_host, device=mesh, layout=ttnn.TILE_LAYOUT, dtype=k_dtype, mesh_mapper=shard)
    k_gathered = ttnn.from_torch(
        torch.zeros_like(k_host[:1]),
        device=mesh,
        layout=ttnn.TILE_LAYOUT,
        dtype=k_dtype,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    return q_dev, w_dev, k_local, k_gathered


def _check_paired_keys_trace_replay(shape, expect_error):
    """A query sees only completed pairs across striped K, including after a shorter replay."""
    from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal

    ranks = shape[0] * shape[1]
    tokens = 160 * ranks
    pairs = 256 * ranks
    heads, dim = 8, 128
    # One active query channel and gate make the exact score equal to the key's first channel.
    # Distinct adjacent stripes expose a misplaced remote band even with the right causal mask.
    ids = torch.arange(pairs)
    values = (2 ** ((ids // 32 + ids % 11) % 6)).to(torch.bfloat16)
    keys = torch.zeros(1, 1, pairs, dim, dtype=torch.bfloat16)
    keys[0, 0, :, 0] = values
    queries = torch.zeros(1, heads, tokens, dim, dtype=torch.bfloat16)
    queries[..., 0] = 1
    gates = torch.zeros(1, 1, tokens, heads, dtype=torch.bfloat16)
    gates[..., 0] = 1

    mesh, semaphores, subdevice, stall = open_mesh_ccl(shape)
    trace = None
    try:
        striped_keys = keys.reshape(-1, ranks, 32, dim).transpose(0, 1).reshape_as(keys)
        q, w, local, gathered = _full_mesh_inputs(mesh, queries, gates, striped_keys)

        def scalar(value):
            return ttnn.from_torch(
                torch.tensor([[[[value]]]]), dtype=ttnn.uint32, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
            )

        start = ttnn.to_device(scalar(0), mesh)
        end = ttnn.to_device(scalar(127), mesh)
        poison = ttnn.from_torch(
            torch.full((1, 1, tokens, pairs // 32), -123.0, dtype=torch.bfloat16),
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
        )
        maxima = ttnn.to_device(poison, mesh)

        options = dict(
            cluster_axis=None,
            topology=ttnn.Topology.Ring,
            num_links=2,
            ag_sub_device_id=subdevice,
            key_compression_ratio=2,
            block_cyclic_chunk_local=64,
            chunk_start_idx_tensor=start,
            valid_end_tensor=end,
            program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=320),
            block_max_output=maxima,
        )

        def score(**changes):
            return ttnn.experimental.ring_indexer_score_dsa(q, gathered, w, local, semaphores, **(options | changes))

        for change in (
            {"cluster_axis": 0},
            {"block_cyclic_chunk_local": None},
            {"chunk_start_idx_tensor": None},
            {"valid_end_tensor": None},
        ):
            with expect_error(RuntimeError, "ratio 2 requires a full-mesh block-cyclic ring"):
                score(**change)

        # The capture must rebind both metadata addresses on the warmed program-cache hit.
        warm_start = ttnn.to_device(scalar(0), mesh)
        warm_end = ttnn.to_device(scalar(127), mesh)
        warm = score(chunk_start_idx_tensor=warm_start, valid_end_tensor=warm_end)
        ttnn.synchronize_device(mesh, sub_device_ids=stall)
        ttnn.deallocate(warm)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            result = score()
        finally:
            ttnn.end_trace_capture(mesh, trace)
        concat = ttnn.ConcatMeshToTensor(mesh, dim=2)
        for offset, stop in ((64, 64 + tokens), (0, 127), (0, 63)):
            ttnn.copy_host_to_device_tensor(scalar(offset), start)
            ttnn.copy_host_to_device_tensor(scalar(stop), end)
            ttnn.copy_host_to_device_tensor(poison, maxima)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            committed = stop // 64 * 32
            rows = min(tokens, stop - offset)
            got = ttnn.to_torch(result, mesh_composer=concat)[0, 0, :rows, :committed]
            visible = 2 * ids[:committed] + 1 <= offset + torch.arange(rows)[:, None]
            assert_equal(~visible, torch.isneginf(got), name="future pairs")
            expected = values[:committed].expand(rows, -1)
            assert_equal(expected[visible], got[visible], name="visible pair scores", bitwise=True)
            blocks = ttnn.to_torch(maxima, mesh_composer=concat)
            if committed:
                masked = expected.masked_fill(~visible, float("-inf"))
                expected_max = masked.reshape(rows, committed // 32, 32).amax(dim=-1)
                actual_max = blocks[0, 0, :rows, : committed // 32]
                torch.testing.assert_close(actual_max, expected_max, atol=0, rtol=0)
            assert (blocks[..., committed // 32 :] == -123).all(), "an incomplete or stale block was published"
    finally:
        try:
            if trace is not None:
                ttnn.release_trace(mesh, trace)
        finally:
            close_mesh_ccl(mesh)


def check_transposed_fp32_scores(shape, expect_error):
    """Compare physical BFP4/BFP8 signed-head scoring and replayed causal bounds with a decoded host oracle."""
    ranks = shape[0] * shape[1]
    chunk = ranks * 160
    with ExitStack() as cleanup:
        mesh, semaphores, subdevice, stall = open_mesh_ccl(shape, trace_region_size=64 << 20)
        cleanup.callback(close_mesh_ccl, mesh)
        rng = torch.Generator().manual_seed(1799)
        width = ranks * 192
        query = torch.randn((1, 32, 160, 128), generator=rng)
        keys = torch.randn((width, 128), generator=rng)
        weights = torch.randn((1, 1, 160, 32), generator=rng).bfloat16()
        tiled = dict(layout=ttnn.TILE_LAYOUT)
        # Decode the actual packed operands on the host, independent of the device score implementation.
        q_host = ttnn.from_torch(query, dtype=ttnn.bfloat4_b, **tiled)
        query = ttnn.to_torch(q_host).float()[0]
        keys = ttnn.to_torch(ttnn.from_torch(keys, dtype=ttnn.bfloat8_b, **tiled)).float()
        ordered = keys.reshape(-1, ranks, 32, 128).transpose(0, 1).reshape(1, 1, width, 128)
        local = ttnn.from_torch(
            ordered, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2), dtype=ttnn.bfloat8_b, **tiled
        )
        q = ttnn.from_torch(query[None], dtype=ttnn.bfloat4_b, device=mesh, **tiled)
        w = ttnn.from_torch(weights, device=mesh, **tiled)
        gathered = ttnn.from_torch(
            torch.zeros_like(ordered),
            dtype=ttnn.bfloat8_b,
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        maxima = ttnn.zeros((1, 1, 160, width // 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)

        def metadata(value):
            return ttnn.from_torch(
                torch.tensor([[[[value]]]]), dtype=ttnn.uint32, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
            )

        start, end = [ttnn.to_device(metadata(i), mesh) for i in (0, chunk)]

        def run(gates=w, **overrides):
            options = dict(
                ag_sub_device_id=subdevice,
                cluster_axis=None,
                num_links=2,
                topology=ttnn.Topology.Linear,
                key_compression_ratio=2,
                block_cyclic_chunk_local=64,
                full_mesh_outer_axis=0,
                chunk_start_idx_tensor=start,
                valid_end_tensor=end,
                program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=32),
                compute_kernel_config=ttnn.types.BlackholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
                ),
                block_max_output=maxima,
            )
            return ttnn.experimental.ring_indexer_score_dsa(
                q, gathered, gates, local, semaphores, **(options | overrides)
            )

        with expect_error(RuntimeError, "requires fp32_dest_acc_en=false"):
            run(program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=64))
        with expect_error(RuntimeError, "bfloat4_b for transposed FP32 scoring"):
            run(compute_kernel_config=None)

        warm = run()
        ttnn.synchronize_device(mesh, sub_device_ids=stall)
        ttnn.deallocate(warm)
        for tile in (ttnn.Tile([32, 32], transpose_tile=True), ttnn.Tile([16, 32])):
            bad_gates = ttnn.from_torch(weights, device=mesh, layout=ttnn.TILE_LAYOUT, tile=tile)
            with expect_error(RuntimeError, "requires standard nontransposed 32x32 tiles"):
                run(gates=bad_gates)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        cleanup.callback(ttnn.release_trace, mesh, trace)
        try:
            scores = run()
        finally:
            ttnn.end_trace_capture(mesh, trace)
        for pos in (0, chunk):
            ttnn.copy_host_to_device_tensor(metadata(pos), start)
            ttnn.copy_host_to_device_tensor(metadata(pos + chunk), end)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            # Both the first and a remote chip consume the independently packed keys.
            for rank in (0, min(5, ranks - 1)):
                row_base = pos + rank * 160
                extent = ((row_base + 160) // 2 + 31) // 32 * 32
                got = ttnn.to_torch(ttnn.get_device_tensors(scores)[rank])[0, 0, :, :extent].float()
                mx = ttnn.to_torch(ttnn.get_device_tensors(maxima)[rank])[0, 0, :, : extent // 32].float()
                ref = (torch.einsum("hqd,kd->qkh", query, keys[:extent]).relu() * weights[0, 0].float()[:, None]).sum(
                    -1
                )
                valid = torch.arange(extent) < ((row_base + torch.arange(160) + 1) // 2)[:, None]
                assert (got[valid] - ref[valid]).norm() <= 0.012 * ref[valid].norm()
                # The ranker may ignore whole tiles beyond the active group's prefix.
                last_block = ((row_base + torch.arange(160) + 1) // 2) // 32
                written = torch.arange(extent) // 32 <= last_block[:, None]
                assert torch.isneginf(got[written & ~valid]).all()
                for block in range(extent // 32):
                    used = block < last_block
                    assert torch.equal(mx[used, block], got[used, 32 * block : 32 * (block + 1)].amax(-1))
