# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from tt_py_test_utils_common.mesh_partition import gen_tensor

import torch
import pytest
from loguru import logger
import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_equal, comp_pcc
from tests.ttnn.utils_for_testing import assert_with_pcc

from models.perf.benchmarking_utils import BenchmarkData, BenchmarkProfiler
from tracy import signpost


def run_mesh_partition_test(
    mesh_device,
    per_device_output_shape,
    dim,
    num_iters,
    warmup_iters,
    trace_mode,
    dtype,
    layout,
    cluster_axis,
    mesh_axes,
    mesh_shape,
    input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
    output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
    scheme="random",
    profiler=BenchmarkProfiler(),
):
    mesh_device.enable_program_cache()
    torch.manual_seed(2005)

    output_tensor_goldens_list = []
    tt_input_tensors_list = []
    for it in range(num_iters):
        input, output = gen_tensor(dim, per_device_output_shape, mesh_axes, mesh_shape, cluster_axis, scheme=scheme)

        output_tensor_goldens_list.append(output)

        tt_input = ttnn.from_torch(
            input,
            device=mesh_device,
            layout=layout,
            dtype=dtype,
            memory_config=input_memory_config,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=mesh_axes, mesh_shape=mesh_shape),
        )
        if it == 0:
            logger.info(f"input shape {input.shape}")
            logger.info(f"tt_input per-device shape {tt_input.shape}")
        tt_input_tensors_list.append(tt_input)

    tt_out_tensor_list = []

    def run_op(n_iters, store_all_results=True):
        tt_output_list = []
        with mesh_device.cache_entries_counter.measure():
            for i in range(n_iters):
                buffer_index = 0 if trace_mode else i
                tt_out_tensor = ttnn.mesh_partition(
                    tt_input_tensors_list[buffer_index],
                    dim,
                    cluster_axis=cluster_axis,
                    memory_config=output_memory_config,
                )
                if not trace_mode:
                    ttnn.synchronize_device(mesh_device)
                if store_all_results:
                    tt_output_list.append(tt_out_tensor)
            if store_all_results:
                return tt_output_list
            else:
                return [tt_out_tensor]

    if trace_mode:
        # compile run:
        logger.info("Compiling model")
        tt_out_tensor_list = run_op(1, store_all_results=False)

        logger.info("Capturing Warmup")
        logger.info("Warmup iteration: ", warmup_iters)
        if warmup_iters > 0:
            trace_id_warmup = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            run_op(warmup_iters, store_all_results=False)
            ttnn.end_trace_capture(mesh_device, trace_id_warmup, cq_id=0)
            ttnn.synchronize_device(mesh_device)

        logger.info("Capturing Trace")
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        tt_out_tensor_list = run_op(num_iters, store_all_results=False)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh_device)

        # Rebind live arguments to another input; the captured output must still match input 0.
        cache_entries = mesh_device.num_program_cache_entries()
        eager_output = ttnn.mesh_partition(
            tt_input_tensors_list[-1], dim, cluster_axis=cluster_axis, memory_config=output_memory_config
        )
        assert mesh_device.num_program_cache_entries() == cache_entries
        ttnn.synchronize_device(mesh_device)
        del eager_output

        logger.info("Starting Trace perf test...")
        profiler.start("reduce-scatter-trace-warmup")
        if warmup_iters > 0:
            ttnn.execute_trace(mesh_device, trace_id_warmup, blocking=False)
            ttnn.release_trace(mesh_device, trace_id_warmup)
            ttnn.synchronize_device(mesh_device)
        profiler.end("reduce-scatter-trace-warmup")

        signpost("start")
        profiler.start("reduce-scatter-trace")
        ttnn.execute_trace(mesh_device, trace_id, blocking=False)
        ttnn.release_trace(mesh_device, trace_id)
        ttnn.synchronize_device(mesh_device)
        profiler.end("reduce-scatter-trace")
        signpost("stop")

        time_taken = profiler.get_duration("reduce-scatter-trace") - profiler.get_duration(
            "reduce-scatter-trace-warmup"
        )
        logger.info(f"Time taken e2e: {time_taken} s")
    else:
        signpost("start")
        tt_out_tensor_list = run_op(num_iters, store_all_results=True)
        signpost("stop")

    passed = True
    first_failed_tensor_index = None
    failed_indices = []
    expected_pcc = 0.999 if dtype == ttnn.bfloat8_b else 1.0
    for tensor_index in range(len(tt_out_tensor_list)):
        tt_torch_tensor = ttnn.to_torch(
            tt_out_tensor_list[tensor_index],
            mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=mesh_shape, dims=mesh_axes),
        )
        if tensor_index == 0:
            logger.info(f"tt_output per-device shape {tt_out_tensor_list[tensor_index].shape}")
            logger.info(f"golden shape {output_tensor_goldens_list[tensor_index].shape}")
            logger.info(f"tt_torch_tensor shape {tt_torch_tensor.shape}")
        eq, output_results = comp_pcc(tt_torch_tensor, output_tensor_goldens_list[tensor_index], expected_pcc)
        logger.info(f"Output tensor {tensor_index} has result {output_results}")
        if not eq:
            passed = False
            first_failed_tensor_index = tensor_index
            failed_indices = torch.where(tt_torch_tensor != output_tensor_goldens_list[tensor_index])
            break

    logger.info(f"Device has {mesh_device.cache_entries_counter.total} program cache entries")
    assert (
        mesh_device.cache_entries_counter.total == 1 or mesh_device.cache_entries_counter.total == num_iters
    ), f"Device {mesh_device.id} has {mesh_device.cache_entries_counter.total} program cache entries"

    if not passed:
        logger.info(f"Failed indices: {failed_indices}")
        assert eq, f"{first_failed_tensor_index} FAILED: {output_results}"


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "trace_region_size": 10000,
            "dispatch_core_type": ttnn.DispatchCoreType.WORKER,
            "dispatch_core_axis": ttnn.DispatchCoreAxis.ROW,
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("trace_mode", [True])
@pytest.mark.parametrize(
    "mesh_shape, mesh_device", [pytest.param((2, 4), (2, 4), id="2x4_grid")], indirect=["mesh_device"]
)
@pytest.mark.parametrize("per_device_output_shape", [(1, 1, 32, 32)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dim", [0, 1, 2, 3])
@pytest.mark.parametrize("cluster_axis", [0, 1, None])
@pytest.mark.parametrize("mesh_axes", [[0, 1]])
@pytest.mark.parametrize("input_memory_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_memory_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_mesh_partition(
    mesh_device,
    mesh_shape,
    trace_mode,
    per_device_output_shape,
    dtype,
    layout,
    dim,
    cluster_axis,
    mesh_axes,
    input_memory_config,
    output_memory_config,
):
    num_iters = 2
    warmup_iters = 0

    run_mesh_partition_test(
        mesh_device,
        per_device_output_shape,
        dim,
        num_iters,
        warmup_iters,
        trace_mode,
        dtype,
        layout,
        cluster_axis,
        mesh_axes,
        mesh_shape,
        input_memory_config,
        output_memory_config,
        scheme="random",
    )


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "trace_region_size": 16384,
            "dispatch_core_type": ttnn.DispatchCoreType.WORKER,
            "dispatch_core_axis": ttnn.DispatchCoreAxis.ROW,
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("trace_mode", [True, False])
@pytest.mark.parametrize(
    "mesh_shape, mesh_device", [pytest.param((2, 4), (2, 4), id="2x4_grid")], indirect=["mesh_device"]
)
@pytest.mark.parametrize("per_device_output_shape, dim", [((16, 1, 1, 7168), 0), ((1, 1, 8, 7168), 2)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("cluster_axis", [0, 1, None])
@pytest.mark.parametrize("mesh_axes", [[0, 1]])
@pytest.mark.parametrize("input_memory_config", [ttnn.L1_MEMORY_CONFIG])
@pytest.mark.parametrize("output_memory_config", [ttnn.L1_MEMORY_CONFIG])
@pytest.mark.parametrize("use_sharding", [False, True])
def test_mesh_partition_rm(
    mesh_device,
    mesh_shape,
    trace_mode,
    per_device_output_shape,
    dtype,
    layout,
    dim,
    cluster_axis,
    mesh_axes,
    input_memory_config,
    output_memory_config,
    use_sharding,
):
    if use_sharding:
        input_shape = list(per_device_output_shape)
        input_shape[dim] *= mesh_device.get_num_devices() if cluster_axis is None else mesh_shape[cluster_axis]
        input_memory_config, output_memory_config = [
            ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(y=1, x=8), ttnn.ShardStrategy.HEIGHT)
            for shape in (input_shape, per_device_output_shape)
        ]
    num_iters = 2
    warmup_iters = 0

    run_mesh_partition_test(
        mesh_device,
        per_device_output_shape,
        dim,
        num_iters,
        warmup_iters,
        trace_mode,
        dtype,
        layout,
        cluster_axis,
        mesh_axes,
        mesh_shape,
        input_memory_config,
        output_memory_config,
        scheme="random",
    )


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "trace_region_size": 16384,
            "dispatch_core_type": ttnn.DispatchCoreType.WORKER,
            "dispatch_core_axis": ttnn.DispatchCoreAxis.ROW,
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("trace_mode", [True, False])
@pytest.mark.parametrize(
    "mesh_shape, mesh_device", [pytest.param((2, 4), (2, 4), id="2x4_grid")], indirect=["mesh_device"]
)
# Row-major split on the last dim: each device's slice starts at a different byte offset within a row, so the
# per-device slice programs differ in compile-time args and buffer sizes, not only in runtime args.
# 64 bf16 = 128 B per device piece, so every start is L1-aligned. 36 bf16 = 72 B, so only even-indexed devices start
# L1-aligned; with sharding, aligned and misaligned devices take different slice program factories.
@pytest.mark.parametrize(
    "per_device_output_shape", [(1, 1, 8, 64), (1, 1, 8, 36)], ids=["w_begin_aligned", "w_begin_misaligned"]
)
@pytest.mark.parametrize("dim", [3])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("cluster_axis", [0, 1, None])
@pytest.mark.parametrize("mesh_axes", [[0, 1]])
@pytest.mark.parametrize("use_sharding", [False, True])
def test_mesh_partition_rm_last_dim(
    mesh_device,
    mesh_shape,
    trace_mode,
    per_device_output_shape,
    dim,
    dtype,
    layout,
    cluster_axis,
    mesh_axes,
    use_sharding,
):
    input_memory_config, output_memory_config = ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
    if use_sharding:
        input_shape = list(per_device_output_shape)
        input_shape[dim] *= mesh_device.get_num_devices() if cluster_axis is None else mesh_shape[cluster_axis]
        input_memory_config, output_memory_config = [
            ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(y=1, x=8), ttnn.ShardStrategy.HEIGHT)
            for shape in (input_shape, per_device_output_shape)
        ]

    run_mesh_partition_test(
        mesh_device,
        per_device_output_shape,
        dim,
        2,  # num_iters
        0,  # warmup_iters
        trace_mode,
        dtype,
        layout,
        cluster_axis,
        mesh_axes,
        mesh_shape,
        input_memory_config,
        output_memory_config,
        scheme="random",
    )


@pytest.mark.parametrize(
    "mesh_shape, mesh_device", [pytest.param((2, 4), (2, 4), id="2x4_grid")], indirect=["mesh_device"]
)
@pytest.mark.parametrize("per_device_output_shape, dim", [((1, 4, 1, 576), 1), ((1, 4, 1, 576), 3)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("cluster_axis", [1])
@pytest.mark.parametrize("mesh_axes", [[0, 1]])
@pytest.mark.parametrize("input_memory_config", [ttnn.L1_MEMORY_CONFIG])
@pytest.mark.parametrize("output_memory_config", [ttnn.L1_MEMORY_CONFIG])
def test_mesh_partition_tile(
    mesh_device,
    mesh_shape,
    per_device_output_shape,
    dtype,
    layout,
    dim,
    cluster_axis,
    mesh_axes,
    input_memory_config,
    output_memory_config,
):
    num_iters = 2
    warmup_iters = 0

    run_mesh_partition_test(
        mesh_device,
        per_device_output_shape,
        dim,
        num_iters,
        warmup_iters,
        False,
        dtype,
        layout,
        cluster_axis,
        mesh_axes,
        mesh_shape,
        input_memory_config,
        output_memory_config,
        scheme="random",
    )


@pytest.mark.parametrize(
    "mesh_shape, mesh_device", [pytest.param((2, 4), (2, 4), id="2x4_grid")], indirect=["mesh_device"]
)
@pytest.mark.parametrize("cluster_axis, length", [(1, 5376), (0, 2048), (1, 128)])
def test_mesh_partition_1d_tile(mesh_device, mesh_shape, cluster_axis, length):
    """A rank-1 TILE tensor partitions like a ROW_MAJOR one instead of failing slice's tile height check (#37676)."""
    torch_input = torch.arange(length, dtype=torch.float32).bfloat16()
    tt_input = ttnn.from_torch(
        torch_input,
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        # One placement per mesh axis, so that the output's label can be read by axis.
        mesh_mapper=ttnn.create_mesh_mapper(
            mesh_device,
            ttnn.MeshMapperConfig([ttnn.PlacementReplicate(), ttnn.PlacementReplicate()], ttnn.MeshShape(*mesh_shape)),
        ),
    )

    tt_output = ttnn.mesh_partition(tt_input, 0, cluster_axis=cluster_axis)

    cluster_size = mesh_shape[cluster_axis]
    share = length // cluster_size
    assert tt_output.shape == ttnn.Shape([share])
    assert tt_output.layout == ttnn.TILE_LAYOUT
    placements = tt_output.tensor_topology().placements()
    placement = placements[cluster_axis]
    assert isinstance(placement, ttnn.PlacementShard) and placement.dim == 0, f"expected Shard(0), got {placements}"
    for coord, device_tensor in zip(ttnn.MeshCoordinateRange(mesh_device.shape), ttnn.get_device_tensors(tt_output)):
        index = coord[cluster_axis]
        expected = torch_input[index * share : (index + 1) * share]
        assert torch.equal(ttnn.to_torch(device_tensor), expected), f"device {coord}"


@pytest.mark.parametrize(
    "mesh_shape, mesh_device", [pytest.param((2, 4), (2, 4), id="2x4_grid")], indirect=["mesh_device"]
)
@pytest.mark.parametrize("length", [96, 120])
def test_mesh_partition_1d_tile_rejects_partial_tile_share(mesh_device, mesh_shape, length, expect_error):
    """A share of 24 or 30 elements isn't a whole tile. 120 elements are padded to 128, which splits into 32 per device:
    every device but the first would get the wrong elements."""
    tt_input = ttnn.from_torch(
        torch.zeros(length),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    with expect_error(RuntimeError, "shares of whole 32-wide tiles"):
        ttnn.mesh_partition(tt_input, 0, cluster_axis=1)
