# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import math
from loguru import logger
import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_equal, comp_pcc

from ttnn import ShardTensor2dMesh, ConcatMesh2dToTensor


def pad_chunks_along_dim(chunks, dim, padding_left, padding_right, padding_mode="zeros"):
    """
    Pad each chunk with neighbor data along *dim*.  At boundaries, use zeros
    or replicate the edge value depending on *padding_mode*.

    Returns a list of padded chunks (same length as *chunks*).
    """
    n = len(chunks)
    padded = []
    for i in range(n):
        chunk = chunks[i]
        # Left padding
        left_parts = []
        for p in range(padding_left):
            if i == 0:
                if padding_mode == "zeros":
                    left_parts.append(torch.zeros_like(torch.narrow(chunk, dim, 0, 1)))
                else:
                    left_parts.append(torch.narrow(chunk, dim, 0, 1))
            else:
                left_parts.append(torch.narrow(chunks[i - 1], dim, chunks[i - 1].shape[dim] - padding_left + p, 1))
        # Right padding
        right_parts = []
        for p in range(padding_right):
            if i == n - 1:
                if padding_mode == "zeros":
                    right_parts.append(torch.zeros_like(torch.narrow(chunk, dim, 0, 1)))
                else:
                    right_parts.append(torch.narrow(chunk, dim, chunk.shape[dim] - 1, 1))
            else:
                right_parts.append(torch.narrow(chunks[i + 1], dim, p, 1))
        padded.append(torch.cat(left_parts + [chunk] + right_parts, dim=dim))
    return padded


# ---------------------------------------------------------------------------
# 1D neighbor pad
# ---------------------------------------------------------------------------


def run_neighbor_pad_1d_impl(
    mesh_device,
    input_shape,
    halo_shard_dim,
    other_shard_dim,
    padding_left,
    padding_right,
    padding_mode,
    cluster_axis,
    num_links,
    input_dtype,
    layout,
    mem_config_input,
    mem_config_output,
    enable_trace,
    neighbor_pad_topology,
    num_iters,
    use_persistent_output_buffer=False,
):
    torch.manual_seed(0)

    ##### All gather setup #####
    compute_grid_size = mesh_device.compute_with_storage_grid_size()
    ccl_sub_device_crs = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(compute_grid_size.x - 1, compute_grid_size.y - 1))}
    )
    worker_sub_device = ttnn.SubDevice(
        [
            ccl_sub_device_crs,
        ]
    )
    worker_sub_device_id = ttnn.SubDeviceId(0)
    sub_device_stall_group = [worker_sub_device_id]

    sub_device_manager = mesh_device.create_sub_device_manager([worker_sub_device], 0)
    mesh_device.load_sub_device_manager(sub_device_manager)
    mesh_device.set_sub_device_stall_group(sub_device_stall_group)

    # create global semaphore handles
    neighbor_semaphore_handles = [
        ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0) for _ in range(num_iters)
    ]
    barrier_semaphore_handles = [
        ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0) for _ in range(num_iters)
    ]

    ##### Neighbor pad input setup #####
    logger.info(f"Neighbor pad input shape: {input_shape}")
    logger.info(f"Neighbor pad dim: {halo_shard_dim}")

    input_tensor_mesh_list = []
    np_output_tensor_goldens_list = []

    # Make sure input shape is padded
    input_shape[halo_shard_dim] = (
        math.ceil(input_shape[halo_shard_dim] / mesh_device.shape[cluster_axis]) * mesh_device.shape[cluster_axis]
    )
    input_shape[other_shard_dim] = (
        math.ceil(input_shape[other_shard_dim] / mesh_device.shape[1 - cluster_axis])
        * mesh_device.shape[1 - cluster_axis]
    )

    # Create persistent output buffer if requested
    persistent_output_buffer = None
    if use_persistent_output_buffer:
        num_chunks = mesh_device.shape[cluster_axis]
        output_shape = list(input_shape)
        output_shape[halo_shard_dim] += num_chunks * (padding_left + padding_right)
        dims = [None, None]
        dims[cluster_axis] = halo_shard_dim
        dims[1 - cluster_axis] = other_shard_dim
        persistent_output_buffer = ttnn.from_torch(
            torch.zeros(output_shape).bfloat16(),
            device=mesh_device,
            layout=layout,
            dtype=input_dtype,
            memory_config=mem_config_output,
            mesh_mapper=ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
        )

    for i in range(num_iters):
        input_tensor = torch.rand(input_shape).bfloat16()
        num_chunks = mesh_device.shape[cluster_axis]
        chunks = list(torch.chunk(input_tensor, num_chunks, halo_shard_dim))
        padded = pad_chunks_along_dim(chunks, halo_shard_dim, padding_left, padding_right, padding_mode)
        np_output_tensor_goldens_list.append(torch.cat(padded, dim=halo_shard_dim))

        dims = [None, None]
        dims[cluster_axis] = halo_shard_dim
        dims[1 - cluster_axis] = other_shard_dim
        input_tensor_mesh = ttnn.from_torch(
            input_tensor,
            device=mesh_device,
            layout=layout,
            dtype=input_dtype,
            memory_config=mem_config_input,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
        )

        input_tensor_mesh_list.append(input_tensor_mesh)

    ##### Perform the TT ops #####

    def run_op(i):
        return ttnn.experimental.neighbor_pad_async(
            input_tensor_mesh_list[i],
            [halo_shard_dim],
            [padding_left],
            [padding_right],
            padding_mode,
            [cluster_axis],
            [neighbor_semaphore_handles[i]],
            [barrier_semaphore_handles[i]],
            num_links=[num_links],
            memory_config=mem_config_output,
            topology=neighbor_pad_topology,
            persistent_output_buffer=persistent_output_buffer,
        )

    def verify(tt_out_tensor, golden_idx):
        tt_np_out = ttnn.from_device(tt_out_tensor)
        dims[cluster_axis] = halo_shard_dim
        dims[1 - cluster_axis] = other_shard_dim
        tt_np_out = ttnn.to_torch(
            tt_np_out,
            mesh_composer=ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
        )
        eq, output = comp_pcc(tt_np_out, np_output_tensor_goldens_list[golden_idx], 1)
        logger.info(f"{output}, iteration {golden_idx}")
        assert eq, f"{golden_idx} FAILED np: {output}"

    if enable_trace:
        # Compile the op
        tt_neighbor_pad_out_tensor = run_op(0)
        ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
        logger.info(f"Done compiling Op")

        # Capture the trace
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        tt_neighbor_pad_out_tensor = run_op(0)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
        logger.info(f"Done capturing trace")

        # Execute trace
        for i in range(num_iters):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
            verify(tt_neighbor_pad_out_tensor, 0)
        logger.info(f"Done executing trace")
    else:
        for i in range(num_iters):
            tt_neighbor_pad_out_tensor = run_op(i)
            ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)
            verify(tt_neighbor_pad_out_tensor, i)
            logger.info(f"Done iteration {i}")

    mesh_device.reset_sub_device_stall_group()
    mesh_device.clear_loaded_sub_device_manager()


# ---------------------------------------------------------------------------
# 2D neighbor pad
# ---------------------------------------------------------------------------


def compute_2d_pad_golden(input_tensor, mesh_shape, h_dim, w_dim, h_axis, w_axis, pH, pW, padding_mode="zeros"):
    """
    Compute per-device golden output for 2D neighbor pad.
    Pads h_dim along h_axis, then w_dim along w_axis.
    Returns dict mapping (mesh_row, mesh_col) -> expected per-device tensor.
    """
    h_factor = mesh_shape[h_axis]
    w_factor = mesh_shape[w_axis]

    # Step 1: Chunk along H, pad H boundaries
    h_chunks = list(torch.chunk(input_tensor, h_factor, dim=h_dim))
    h_padded = pad_chunks_along_dim(h_chunks, h_dim, pH, pH, padding_mode)

    # Step 2: For each H chunk, chunk along W and pad W boundaries
    goldens = {}
    for h_idx in range(h_factor):
        w_chunks = list(torch.chunk(h_padded[h_idx], w_factor, dim=w_dim))
        w_padded = pad_chunks_along_dim(w_chunks, w_dim, pW, pW, padding_mode)
        for w_idx in range(w_factor):
            key = (h_idx, w_idx) if h_axis == 0 else (w_idx, h_idx)
            goldens[key] = w_padded[w_idx]

    return goldens


def run_neighbor_pad_2d_impl(
    mesh_device,
    input_shape,
    h_dim,
    w_dim,
    h_axis,
    w_axis,
    pH,
    pW,
    padding_mode,
    num_links,
    input_dtype,
    topology,
    use_persistent_output_buffer=False,
    runtime_shape=False,
):
    """Run fused 2D neighbor pad and compare per-device against golden."""
    mesh_shape = tuple(mesh_device.shape)
    h_factor = mesh_shape[h_axis]
    w_factor = mesh_shape[w_axis]

    assert input_shape[h_dim] % h_factor == 0, f"H dim {input_shape[h_dim]} not divisible by {h_factor}"
    assert input_shape[w_dim] % w_factor == 0, f"W dim {input_shape[w_dim]} not divisible by {w_factor}"

    torch.manual_seed(42)
    input_tensor = torch.rand(input_shape).bfloat16()
    goldens = compute_2d_pad_golden(input_tensor, mesh_shape, h_dim, w_dim, h_axis, w_axis, pH, pW, padding_mode)

    # Sub-device setup
    compute_grid_size = mesh_device.compute_with_storage_grid_size()
    ccl_sub_device_crs = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(compute_grid_size.x - 1, compute_grid_size.y - 1))}
    )
    worker_sub_device = ttnn.SubDevice([ccl_sub_device_crs])
    worker_sub_device_id = ttnn.SubDeviceId(0)
    sub_device_stall_group = [worker_sub_device_id]
    sub_device_manager = mesh_device.create_sub_device_manager([worker_sub_device], 0)
    mesh_device.load_sub_device_manager(sub_device_manager)
    mesh_device.set_sub_device_stall_group(sub_device_stall_group)

    # Semaphores
    h_neighbor_sem = ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0)
    w_neighbor_sem = ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0)
    barrier_sem = ttnn.create_global_semaphore(mesh_device, ccl_sub_device_crs, 0)

    # Shard input to mesh
    dims = [None, None]
    dims[h_axis] = h_dim
    dims[w_axis] = w_dim
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)

    # Create persistent output buffer if requested
    persistent_output_buffer = None
    if use_persistent_output_buffer:
        output_shape = list(input_shape)
        output_shape[h_dim] += h_factor * (pH + pH)
        output_shape[w_dim] += w_factor * (pW + pW)
        persistent_output_buffer = ttnn.from_torch(
            torch.zeros(output_shape).bfloat16(),
            device=mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=input_dtype,
            memory_config=mem_config,
            mesh_mapper=ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims),
        )

    input_tensor_mesh = ttnn.from_torch(
        input_tensor,
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=input_dtype,
        memory_config=mem_config,
        mesh_mapper=ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims),
    )

    # Run fused 2D neighbor pad
    output_tensor = ttnn.experimental.neighbor_pad_async(
        input_tensor_mesh,
        [h_dim, w_dim],
        [pH, pW],
        [pH, pW],
        padding_mode,
        [h_axis, w_axis],
        [h_neighbor_sem, w_neighbor_sem],
        [barrier_sem],
        num_links=[num_links, num_links],
        memory_config=mem_config,
        topology=topology,
        persistent_output_buffer=persistent_output_buffer,
        runtime_shape=runtime_shape,
    )
    ttnn.synchronize_device(mesh_device, sub_device_ids=sub_device_stall_group)

    # Compare per-device
    output_host = ttnn.from_device(output_tensor)
    device_tensors = ttnn.get_device_tensors(output_host)

    for row in range(mesh_shape[0]):
        for col in range(mesh_shape[1]):
            device_idx = row * mesh_shape[1] + col
            dev_tensor = ttnn.to_torch(device_tensors[device_idx])
            golden = goldens[(row, col)]

            assert (
                dev_tensor.shape == golden.shape
            ), f"Device ({row},{col}): shape mismatch: got {dev_tensor.shape}, expected {golden.shape}"
            eq, output = comp_equal(dev_tensor, golden)
            assert eq, f"Device ({row},{col}): {output}"

    mesh_device.reset_sub_device_stall_group()
    mesh_device.clear_loaded_sub_device_manager()


# ---------------------------------------------------------------------------
# 1D tests
# ---------------------------------------------------------------------------


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("num_links", [1], ids=["1link"])
@pytest.mark.parametrize(
    "input_shape, halo_shard_dim, other_shard_dim, layout, input_dtype, padding_left, padding_right, padding_mode, cluster_axis, enable_trace, num_iters, use_persistent_output_buffer",
    [
        ([28, 60, 106, 768], 0, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 2, 0, "replicate", 1, True, 10, False),  # perf
        (
            [82, 120, 212, 512],
            0,
            2,
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            2,
            0,
            "replicate",
            1,
            False,
            1,
            False,
        ),  # check
        ([28, 60, 106, 768], 2, 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 2, 2, "replicate", 1, True, 10, False),  # perf
        ([28, 60, 106, 768], 2, 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 2, 2, "zeros", 1, False, 1, False),  # check
        ([8, 12, 16, 32], 2, 0, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 1, 1, "zeros", 1, False, 2, True),  # persistent
    ],
    ids=[
        "mochi_vae_1-perf",
        "mochi_vae_2-check",
        "replicate_width_dim-perf",
        "zeros_width_dim-check",
        "persistent_buffer",
    ],
)
@pytest.mark.parametrize(
    "mem_config_input, mem_config_output",
    [
        (
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        )
    ],
)
@pytest.mark.parametrize(
    "device_params, neighbor_pad_topology",
    [
        ({"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 90112}, ttnn.Topology.Linear),
    ],
    indirect=["device_params"],
    ids=["fabric_linear"],
)
def test_neighbor_pad_async_1d(
    mesh_device,
    input_shape,
    halo_shard_dim,
    other_shard_dim,
    padding_left,
    padding_right,
    padding_mode,
    cluster_axis,
    num_links,
    input_dtype,
    layout,
    mem_config_input,
    mem_config_output,
    enable_trace,
    neighbor_pad_topology,
    num_iters,
    use_persistent_output_buffer,
):
    run_neighbor_pad_1d_impl(
        mesh_device,
        input_shape=input_shape,
        halo_shard_dim=halo_shard_dim,
        other_shard_dim=other_shard_dim,
        padding_left=padding_left,
        padding_right=padding_right,
        padding_mode=padding_mode,
        cluster_axis=cluster_axis,
        num_links=num_links,
        input_dtype=input_dtype,
        layout=layout,
        mem_config_input=mem_config_input,
        mem_config_output=mem_config_output,
        enable_trace=enable_trace,
        neighbor_pad_topology=neighbor_pad_topology,
        num_iters=num_iters,
        use_persistent_output_buffer=use_persistent_output_buffer,
    )


# ---------------------------------------------------------------------------
# 2D tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["2x4"], indirect=True)
@pytest.mark.parametrize(
    "input_shape, h_dim, w_dim, h_axis, w_axis, pH, pW, use_persistent_output_buffer",
    [
        # 5D: [B, T, H, W, C] — H along axis 0, W along axis 1
        ([1, 2, 8, 16, 32], 2, 3, 0, 1, 1, 1, False),
        ([1, 3, 10, 16, 32], 2, 3, 0, 1, 1, 1, False),
        # VAE conv_0 shape (full H=90, W=160)
        ([1, 3, 90, 160, 32], 2, 3, 0, 1, 1, 1, False),
        # Flipped axes: H along axis 1, W along axis 0
        ([1, 2, 16, 8, 32], 2, 3, 1, 0, 1, 1, False),
        # 4D tensor [B, H, W, C]
        ([2, 8, 16, 32], 1, 2, 0, 1, 1, 1, False),
        # Larger channel dim
        ([1, 2, 10, 16, 384], 2, 3, 0, 1, 1, 1, False),
        # Padding > 1
        ([1, 2, 8, 16, 32], 2, 3, 0, 1, 2, 2, False),
        # Persistent output buffer
        ([1, 2, 8, 16, 32], 2, 3, 0, 1, 1, 1, True),
    ],
    ids=[
        "small_5d_h0w1",
        "medium_5d_h0w1",
        "vae_conv0_h0w1",
        "small_5d_h1w0",
        "small_4d_h0w1",
        "medium_5d_largeC",
        "small_5d_pad2",
        "small_5d_persistent",
    ],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}],
    indirect=True,
)
def test_neighbor_pad_async_2d(
    mesh_device,
    input_shape,
    h_dim,
    w_dim,
    h_axis,
    w_axis,
    pH,
    pW,
    use_persistent_output_buffer,
    device_params,
):
    run_neighbor_pad_2d_impl(
        mesh_device,
        input_shape=list(input_shape),
        h_dim=h_dim,
        w_dim=w_dim,
        h_axis=h_axis,
        w_axis=w_axis,
        pH=pH,
        pW=pW,
        padding_mode="zeros",
        num_links=1,
        input_dtype=ttnn.bfloat16,
        topology=ttnn.Topology.Linear,
        use_persistent_output_buffer=use_persistent_output_buffer,
    )


# Shapes of the FLUX.2 klein VAE's halo exchange, [1, N, H, W, C] with H across
# mesh axis 0, W across axis 1.
NEIGHBOR_PAD_2D_SIZES = [[1, 1, 16, 32, 64], [1, 1, 24, 48, 64], [1, 1, 10, 40, 64], [1, 1, 16, 32, 64]]


def run_neighbor_pad_2d_sizes(mesh_device, sizes, pad, runtime_shape, persistent):
    entries = []
    for input_shape in sizes:
        run_neighbor_pad_2d_impl(
            mesh_device,
            input_shape=list(input_shape),
            h_dim=2,
            w_dim=3,
            h_axis=0,
            w_axis=1,
            pH=pad,
            pW=pad,
            padding_mode="zeros",
            num_links=1,
            input_dtype=ttnn.bfloat16,
            topology=ttnn.Topology.Linear,
            use_persistent_output_buffer=persistent,
            runtime_shape=runtime_shape,
        )
        entries.append(mesh_device.num_program_cache_entries())
    return entries


@pytest.mark.timeout(300)
@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["2x4"], indirect=True)
@pytest.mark.parametrize("pad", [1, 2], ids=["pad1", "pad2"])
@pytest.mark.parametrize("persistent", [False, True], ids=["new_output", "persistent"])
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
def test_neighbor_pad_async_2d_runtime_shape_one_program(mesh_device, pad, persistent, device_params):
    # One program serves every H and W; each call's outputs match the golden.
    # The input is written by from_torch on the host, so the counted entries are
    # the op's own.
    entries = run_neighbor_pad_2d_sizes(mesh_device, NEIGHBOR_PAD_2D_SIZES, pad, True, persistent)
    assert entries == [entries[0]] * len(entries), entries


@pytest.mark.timeout(300)
@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["2x4"], indirect=True)
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
def test_neighbor_pad_async_2d_without_runtime_shape_keeps_one_program_per_shape(mesh_device, device_params):
    entries = run_neighbor_pad_2d_sizes(mesh_device, NEIGHBOR_PAD_2D_SIZES, 1, False, False)
    assert entries[1] > entries[0] and entries[2] > entries[1] and entries[3] == entries[2], entries


def run_neighbor_pad_flag_matches_per_shape(
    mesh_device, sizes, dims, pads, axes, num_links, logical_h, t_front_pad, shape_free=True
):
    # Each size runs with runtime_shape, a cache hit after the first, and
    # without it, a program of its own; the outputs must be equal and the flag's
    # calls must add no cache entry after the first size. Where the op isn't
    # shape-free the flag changes nothing, and each size adds one entry. A
    # second flagged call per size, on new data, is a hit in either case, and
    # must match too. logical_h is one value, or a list with one value per size.
    mesh_shape = tuple(mesh_device.shape)
    grid = mesh_device.compute_with_storage_grid_size()
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    sub_device_manager = mesh_device.create_sub_device_manager([ttnn.SubDevice([crs])], 0)
    mesh_device.load_sub_device_manager(sub_device_manager)
    stall_group = [ttnn.SubDeviceId(0)]
    mesh_device.set_sub_device_stall_group(stall_group)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)

    def run(x, runtime_shape, logical_h):
        x_mesh = ttnn.from_torch(
            x,
            device=mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=mem_config,
            mesh_mapper=ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=(2, 3)),
        )
        sems = [ttnn.create_global_semaphore(mesh_device, crs, 0) for _ in range(3)]
        out = ttnn.experimental.neighbor_pad_async(
            x_mesh,
            dims,
            pads,
            pads,
            "zeros",
            axes,
            sems[: len(dims)],
            [sems[2]],
            num_links=num_links,
            memory_config=mem_config,
            topology=ttnn.Topology.Linear,
            logical_h=logical_h,
            t_front_pad=t_front_pad,
            runtime_shape=runtime_shape,
        )
        ttnn.synchronize_device(mesh_device, sub_device_ids=stall_group)
        return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(ttnn.from_device(out))]

    torch.manual_seed(0)
    new_entries = []
    try:
        for i, shape in enumerate(sizes):
            size_logical_h = logical_h[i] if isinstance(logical_h, list) else logical_h
            x = torch.rand(shape).bfloat16()
            before = mesh_device.num_program_cache_entries()
            with_flag = run(x, True, size_logical_h)
            new_entries.append(mesh_device.num_program_cache_entries() - before)
            without_flag = run(x, False, size_logical_h)
            for device, (a, b) in enumerate(zip(with_flag, without_flag)):
                assert torch.equal(a, b), f"{shape}, device {device}"
            x = torch.rand(shape).bfloat16()
            before = mesh_device.num_program_cache_entries()
            with_flag = run(x, True, size_logical_h)
            assert mesh_device.num_program_cache_entries() == before, f"{shape}: the second flagged call missed"
            without_flag = run(x, False, size_logical_h)
            for device, (a, b) in enumerate(zip(with_flag, without_flag)):
                assert torch.equal(a, b), f"{shape}, second call, device {device}"
    finally:
        mesh_device.reset_sub_device_stall_group()
        mesh_device.clear_loaded_sub_device_manager()
    if shape_free:
        assert new_entries[0] > 0 and all(n == 0 for n in new_entries[1:]), new_entries
    else:
        assert all(n == 1 for n in new_entries[1:]), new_entries


@pytest.mark.timeout(300)
@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["2x4"], indirect=True)
@pytest.mark.parametrize(
    "dims, pads, axes, num_links, logical_h, t_front_pad",
    [
        ([2], [1], [0], [1], 0, 0),
        ([2], [2], [0], [2], 0, 0),
        ([2, 3], [1, 1], [0, 1], [2, 1], 0, 0),
        ([2, 3], [1, 1], [0, 1], [1, 1], 0, 2),
        ([2, 3], [1, 1], [0, 1], [1, 1], 9, 0),
    ],
    ids=["1d", "1d_2links_pad2", "2d_2links", "2d_t_front_pad", "2d_logical_h"],
)
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
def test_neighbor_pad_async_runtime_shape_matches_per_shape_program(
    mesh_device, dims, pads, axes, num_links, logical_h, t_front_pad, device_params
):
    # [1, T, H, W, C] with two T batches, so two H links each take one outer
    # dim.
    sizes = [[1, 2, 16, 32, 64], [1, 2, 24, 48, 64], [1, 2, 10, 40, 64]]
    run_neighbor_pad_flag_matches_per_shape(mesh_device, sizes, dims, pads, axes, num_links, logical_h, t_front_pad)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["2x4"], indirect=True)
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
def test_neighbor_pad_async_runtime_shape_logical_h_follows_size(mesh_device, device_params):
    # logical_h changes with the image size, and all sizes still share one
    # program. The sizes are global, H split over 2 devices: 13 masks the last
    # 3 rows of device 1, 0 masks nothing, and 4 masks from row 4 of device 0.
    sizes = [[1, 2, 16, 32, 64], [1, 2, 24, 48, 64], [1, 2, 10, 40, 64]]
    run_neighbor_pad_flag_matches_per_shape(mesh_device, sizes, [2, 3], [1, 1], [0, 1], [1, 1], [13, 0, 4], 0)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["2x4"], indirect=True)
@pytest.mark.parametrize("runtime_shape", [True, False], ids=["runtime_shape", "per_shape"])
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
def test_neighbor_pad_async_logical_w_matches_masked_input(mesh_device, runtime_shape, device_params):
    # A 2D pad with logical_w must give what a pad without it gives for an input
    # whose columns from logical_w on are zero. W is 32, split over 4 devices: 29
    # masks the last 3 columns of device 3, 24 all of device 3, so device 2's
    # right halo must be zero too, and 5 masks from column 5 of device 0. 13 rows
    # of 16 also exercise logical_h together with it.
    mesh_shape = tuple(mesh_device.shape)
    grid = mesh_device.compute_with_storage_grid_size()
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    sub_device_manager = mesh_device.create_sub_device_manager([ttnn.SubDevice([crs])], 0)
    mesh_device.load_sub_device_manager(sub_device_manager)
    stall_group = [ttnn.SubDeviceId(0)]
    mesh_device.set_sub_device_stall_group(stall_group)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)

    def run(x, logical_h, logical_w):
        x_mesh = ttnn.from_torch(
            x,
            device=mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=mem_config,
            mesh_mapper=ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=(2, 3)),
        )
        sems = [ttnn.create_global_semaphore(mesh_device, crs, 0) for _ in range(3)]
        out = ttnn.experimental.neighbor_pad_async(
            x_mesh,
            [2, 3],
            [1, 1],
            [1, 1],
            "zeros",
            [0, 1],
            sems[:2],
            [sems[2]],
            num_links=[1, 1],
            memory_config=mem_config,
            topology=ttnn.Topology.Linear,
            logical_h=logical_h,
            logical_w=logical_w,
            runtime_shape=runtime_shape,
        )
        ttnn.synchronize_device(mesh_device, sub_device_ids=stall_group)
        return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(ttnn.from_device(out))]

    torch.manual_seed(0)
    new_entries = []
    try:
        for logical_h, logical_w in [(0, 29), (13, 24), (0, 5), (13, 0)]:
            x = torch.rand([1, 2, 16, 32, 64]).bfloat16()
            masked = x.clone()
            masked[:, :, :, logical_w or 32 :, :] = 0
            before = mesh_device.num_program_cache_entries()
            with_mask = run(x, logical_h, logical_w)
            new_entries.append(mesh_device.num_program_cache_entries() - before)
            expected = run(masked, logical_h, 0)
            for device, (a, b) in enumerate(zip(with_mask, expected)):
                assert torch.equal(a, b), f"logical_h={logical_h}, logical_w={logical_w}, device {device}"
    finally:
        mesh_device.reset_sub_device_stall_group()
        mesh_device.clear_loaded_sub_device_manager()
    if runtime_shape:
        # logical_w is a runtime arg there, so every value shares the first program.
        assert all(n == 0 for n in new_entries[1:]), new_entries


@pytest.mark.timeout(300)
@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["2x4"], indirect=True)
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
def test_neighbor_pad_async_runtime_shape_no_op_on_dim0(mesh_device, device_params):
    # A pad on dim 0 isn't shape-free, so the flag keeps a program per size.
    sizes = [[2, 1, 16, 32, 64], [2, 1, 24, 48, 64], [2, 1, 10, 40, 64]]
    run_neighbor_pad_flag_matches_per_shape(mesh_device, sizes, [0], [1], [0], [1], 0, 0, shape_free=False)
