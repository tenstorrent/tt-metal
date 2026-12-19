# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
##
from itertools import combinations
from math import prod
from time import sleep

import pytest
import torch
from loguru import logger

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc, assert_equal


TEST_SHAPES = [
    (1, 1, 1, 16),
    (1, 1, 8, 16),
    (1, 1, 1, 64),
    (1, 1, 3, 128),
    (1, 13, 1, 32),
    (1, 1, 1, 32),
    (100, 1, 1, 16),
    (1, 1, 1, 24),
    # (1, 1, 2, 8), alignment issues here too
    # (1, 1, 2, 17), TODO make non-aligned tensors work
    (1, 1, 1, 7168),
    (1, 1, 32, 7168),
]

MESH_SHAPE = (2, 4)


def _linear_coord(coord, mesh_shape):
    return coord[0] * mesh_shape[1] + coord[1]


def _get_test_coords_and_shapes(mesh_shape, tensor_shapes):
    coords = [(i, j) for i in range(mesh_shape[0]) for j in range(mesh_shape[1])]

    # only test all coordinate permutations against the first tensor shape to keep test time reasonable
    for i, shape in enumerate(tensor_shapes):
        if i == 0:
            # here we do coordinate filtering appropriate for 1D fabric
            one_d_filter = lambda cc: cc[0][0] == cc[1][0] or cc[0][1] == cc[1][1]
            yield from map(lambda cc: (shape, cc), filter(one_d_filter, combinations(coords, 2)))
        else:
            yield (shape, (coords[0], coords[1]))


def _get_test_coords_and_shapes_with_layout(mesh_shape, tensor_shapes):
    """Generator that yields (shape, coords, layout) with alternating layouts to reduce test count"""
    coords = [(i, j) for i in range(mesh_shape[0]) for j in range(mesh_shape[1])]
    layouts = [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]
    layout_idx = 0

    # only test all coordinate permutations against the first tensor shape to keep test time reasonable
    for i, shape in enumerate(tensor_shapes):
        if i == 0:
            # here we do coordinate filtering appropriate for 1D fabric
            one_d_filter = lambda cc: cc[0][0] == cc[1][0] or cc[0][1] == cc[1][1]
            for cc in filter(one_d_filter, combinations(coords, 2)):
                yield (shape, cc, layouts[layout_idx % 2])
                layout_idx += 1
        else:
            yield (shape, (coords[0], coords[1]), layouts[layout_idx % 2])
            layout_idx += 1


torch.set_printoptions(threshold=10000)


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("shape_coords_layout", _get_test_coords_and_shapes_with_layout(MESH_SHAPE, TEST_SHAPES))
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_point_to_point(mesh_device, shape_coords_layout, dtype):
    shape, coords, layout = shape_coords_layout

    devices = prod(list(mesh_device.shape))
    multi_device_shape = tuple(s * (devices if i == 0 else 1) for i, s in enumerate(shape))

    lcoord0, lcoord1 = (_linear_coord(c, list(mesh_device.shape)) for c in coords)
    coord0, coord1 = (ttnn.MeshCoordinate(c) for c in coords)

    idx_start0, idx_end0 = lcoord0 * shape[0], (lcoord0 + 1) * shape[0]
    idx_start1, idx_end1 = lcoord1 * shape[0], (lcoord1 + 1) * shape[0]

    input_tensor_torch = torch.zeros(multi_device_shape, dtype=dtype)
    input_tensor_torch[idx_start0:idx_end0, :, :, :] = (
        torch.linspace(1, prod(shape), prod(shape)).reshape(shape).to(dtype=dtype)
    )
    input_tensor = ttnn.from_torch(
        input_tensor_torch,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )

    sent_tensor = ttnn.point_to_point(
        input_tensor,
        coord0,
        coord1,
        topology=ttnn.Topology.Linear,
    )
    sent_tensor_torch = ttnn.to_torch(sent_tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    assert_equal(input_tensor_torch[idx_start0:idx_end0, :, :, :], sent_tensor_torch[idx_start1:idx_end1, :, :, :])

    # test optional output tensor
    return_tensor = ttnn.from_torch(
        torch.zeros(sent_tensor_torch.shape, dtype=dtype),
        layout=layout,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )
    ttnn.point_to_point(
        sent_tensor,
        coord1,
        coord0,
        topology=ttnn.Topology.Linear,
        output_tensor=return_tensor,
    )

    torch_return_tensor = ttnn.to_torch(return_tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    assert_equal(input_tensor_torch[idx_start0:idx_end0, :, :, :], torch_return_tensor[idx_start0:idx_end0, :, :, :])


# Regression: large pages overran the fabric sender slot. float32, since bfloat16 never hit it.
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
def test_point_to_point_float32_page_over_max_payload(mesh_device):
    test_point_to_point(mesh_device, ((1, 1, 32, 1280), ((0, 0), (0, 1)), ttnn.ROW_MAJOR_LAYOUT), torch.float32)


@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 500000}], indirect=True
)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "shape_coords_layout",
    [
        ((1, 1, 1, 16), ((0, 0), (0, 1)), ttnn.ROW_MAJOR_LAYOUT),
        ((1, 1, 1, 16), ((0, 0), (0, 1)), ttnn.TILE_LAYOUT),
    ],
    ids=["row_major", "tile"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_point_to_point_with_device_delay(mesh_device, shape_coords_layout, dtype):
    shape, coords, layout = shape_coords_layout

    devices = prod(list(mesh_device.shape))
    multi_device_shape = tuple(s * (devices if i == 0 else 1) for i, s in enumerate(shape))

    lcoord0, lcoord1 = (_linear_coord(c, list(mesh_device.shape)) for c in coords)
    coord0, coord1 = (ttnn.MeshCoordinate(c) for c in coords)

    idx_start0, idx_end0 = lcoord0 * shape[0], (lcoord0 + 1) * shape[0]
    idx_start1, idx_end1 = lcoord1 * shape[0], (lcoord1 + 1) * shape[0]

    input_tensor_torch = torch.zeros(multi_device_shape, dtype=dtype)
    input_tensor_torch[idx_start0:idx_end0, :, :, :] = (
        torch.linspace(1, prod(shape), prod(shape)).reshape(shape).to(dtype=dtype)
    )
    input_tensor = ttnn.from_torch(
        input_tensor_torch,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )
    input_tensor2 = ttnn.from_torch(
        input_tensor_torch * 2,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )

    delays = []
    for i in range(MESH_SHAPE[0]):
        delay_at_i = []
        for j in range(MESH_SHAPE[1]):
            delay_at_i.append(0)
        delays.append(delay_at_i)
    delays[coord1[0]][coord1[1]] = 800000

    with mesh_device.cache_entries_counter.measure():
        # Compile programs
        sent_tensor = ttnn.point_to_point(
            input_tensor,
            coord0,
            coord1,
            topology=ttnn.Topology.Linear,
        )
        ttnn.apply_device_delay(
            mesh_device, delays
        )  # tests for a potential race by having receive attempt to increment the semaphore before the send is done

        # Capture trace
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        sent_tensor = ttnn.point_to_point(
            input_tensor,
            coord0,
            coord1,
            topology=ttnn.Topology.Linear,
        )
        ttnn.apply_device_delay(
            mesh_device, delays
        )  # tests for a potential race by having receive attempt to increment the semaphore before the send is done
        sent_tensor2 = ttnn.point_to_point(
            input_tensor2,
            coord0,
            coord1,
            topology=ttnn.Topology.Linear,
        )
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh_device)

        # Execute trace
        for i in range(10):
            ttnn.execute_trace(mesh_device, trace_id, blocking=False)

        ttnn.release_trace(mesh_device, trace_id)
        ttnn.synchronize_device(mesh_device)

        # Verify results
        sent_tensor_torch = ttnn.to_torch(sent_tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
        assert_equal(input_tensor_torch[idx_start0:idx_end0, :, :, :], sent_tensor_torch[idx_start1:idx_end1, :, :, :])
        sent_tensor2_torch = ttnn.to_torch(sent_tensor2, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
        assert_equal(
            input_tensor_torch[idx_start0:idx_end0, :, :, :] * 2, sent_tensor2_torch[idx_start1:idx_end1, :, :, :]
        )

    # 1 for send/receive and 1 for device delay
    assert (
        mesh_device.cache_entries_counter.total == 2
    ), f"Device has {mesh_device.cache_entries_counter.total} program cache entries"


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout",
    [
        (ttnn.bfloat16, ttnn.TILE_LAYOUT),
        (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.float32, ttnn.TILE_LAYOUT),
        (ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.uint32, ttnn.TILE_LAYOUT),
        (ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
        (ttnn.bfloat4_b, ttnn.TILE_LAYOUT),
    ],
)
@pytest.mark.parametrize("shape", [(1, 1, 32, 32), (1, 1, 64, 160), (1, 1, 32, 7168)])
def test_point_to_point_intermediate_page_is_packet(mesh_device, dtype, layout, shape):
    coords = ((0, 0), (0, 1))
    devices = prod(list(mesh_device.shape))
    multi_device_shape = tuple(s * (devices if i == 0 else 1) for i, s in enumerate(shape))

    lcoord0, lcoord1 = (_linear_coord(c, list(mesh_device.shape)) for c in coords)
    coord0, coord1 = (ttnn.MeshCoordinate(c) for c in coords)
    idx_start0, idx_end0 = lcoord0 * shape[0], (lcoord0 + 1) * shape[0]
    idx_start1, idx_end1 = lcoord1 * shape[0], (lcoord1 + 1) * shape[0]

    input_tensor_torch = torch.zeros(multi_device_shape, dtype=torch.float32)
    input_tensor_torch[idx_start0:idx_end0] = torch.rand(shape, dtype=torch.float32) * 8 - 4
    input_tensor = ttnn.from_torch(
        input_tensor_torch,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )

    # One intermediate page is one fabric packet, whatever the input layout or dtype.
    spec = ttnn._ttnn.operations.point_to_point.p2p_compute_intermediate_tensor_spec(
        input_tensor, coord0, coord1, ttnn.Topology.Linear
    )
    assert spec.layout == ttnn.ROW_MAJOR_LAYOUT
    assert spec.compute_page_size_bytes() == spec.shape[-1] * 1  # uint8 elements: row bytes == packet bytes
    logger.info(f"intermediate spec: shape={spec.shape} page_size={spec.compute_page_size_bytes()}")

    sent_tensor = ttnn.point_to_point(input_tensor, coord0, coord1, topology=ttnn.Topology.Linear)

    # Reference is the device tensor read back, so block-float quantization cancels out.
    expected = ttnn.to_torch(input_tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    sent_tensor_torch = ttnn.to_torch(sent_tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    assert_equal(expected[idx_start0:idx_end0], sent_tensor_torch[idx_start1:idx_end1])


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
def test_point_to_point_optional_intermediate(mesh_device):
    shape, coords = ((1, 1, 1, 16), ((0, 0), (0, 1)))

    devices = prod(list(mesh_device.shape))
    multi_device_shape = tuple(s * (devices if i == 0 else 1) for i, s in enumerate(shape))

    lcoord0, lcoord1 = (_linear_coord(c, list(mesh_device.shape)) for c in coords)
    coord0, coord1 = (ttnn.MeshCoordinate(c) for c in coords)

    idx_start0, idx_end0 = lcoord0 * shape[0], (lcoord0 + 1) * shape[0]
    idx_start1, idx_end1 = lcoord1 * shape[0], (lcoord1 + 1) * shape[0]

    input_tensor_torch = torch.zeros(multi_device_shape, dtype=torch.bfloat16)
    input_tensor_torch[idx_start0:idx_end0, :, :, :] = (
        torch.linspace(1, prod(shape), prod(shape)).reshape(shape).to(dtype=torch.bfloat16)
    )
    input_tensor = ttnn.from_torch(
        input_tensor_torch,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )

    spec = ttnn._ttnn.operations.point_to_point.p2p_compute_intermediate_tensor_spec(
        input_tensor, coord0, coord1, ttnn.Topology.Linear
    )

    torch_intermediate = torch.zeros(tuple(spec.shape), dtype=torch.uint8)
    tt_intermediate = ttnn.from_torch(torch_intermediate, spec=spec, device=mesh_device)
    sent_tensor = ttnn.point_to_point(
        input_tensor, coord0, coord1, topology=ttnn.Topology.Linear, intermediate_tensor=tt_intermediate
    )
    sent_tensor_torch = ttnn.to_torch(sent_tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    assert_equal(input_tensor_torch[idx_start0:idx_end0, :, :, :], sent_tensor_torch[idx_start1:idx_end1, :, :, :])


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
def test_point_to_point_rejects_intermediate_with_input_layout(mesh_device, expect_error):
    shape, coords = ((1, 1, 32, 32), ((0, 0), (0, 1)))
    devices = prod(list(mesh_device.shape))
    multi_device_shape = tuple(s * (devices if i == 0 else 1) for i, s in enumerate(shape))
    coord0, coord1 = (ttnn.MeshCoordinate(c) for c in coords)

    input_tensor = ttnn.from_torch(
        torch.zeros(multi_device_shape, dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )
    # An intermediate that keeps the input's dtype and TILE layout does not have one packet per page.
    stale_intermediate = ttnn.from_torch(
        torch.zeros((2, 2048), dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "Intermediate tensor spec"):
        ttnn.point_to_point(
            input_tensor, coord0, coord1, topology=ttnn.Topology.Linear, intermediate_tensor=stale_intermediate
        )


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
def test_point_to_point_cache_hit_with_output_tensor(mesh_device):
    # Regression test for issue #45422. Two p2p invocations with the same coord pair
    # (so the second is a program-cache hit) but distinct input/intermediate/output buffers,
    # passing output_tensor=... so that tensor_return_value[1] aliases the optional.
    # Pre-fix, the duplicate-Buffer* aliasing guard in resolve_bindings disabled the
    # cache-hit fast path and the second invocation ran with stale buffer addresses
    # from the first miss, producing garbage output.
    shape, coords = ((1, 1, 1, 16), ((0, 0), (0, 1)))
    coord0, coord1 = (ttnn.MeshCoordinate(c) for c in coords)

    devices = prod(list(mesh_device.shape))
    multi_device_shape = tuple(s * (devices if i == 0 else 1) for i, s in enumerate(shape))
    lcoord0, lcoord1 = (_linear_coord(c, list(mesh_device.shape)) for c in coords)
    idx_start0, idx_end0 = lcoord0 * shape[0], (lcoord0 + 1) * shape[0]
    idx_start1, idx_end1 = lcoord1 * shape[0], (lcoord1 + 1) * shape[0]

    def _make_inputs(seed):
        torch.manual_seed(seed)
        t = torch.zeros(multi_device_shape, dtype=torch.bfloat16)
        t[idx_start0:idx_end0, :, :, :] = torch.rand(shape, dtype=torch.bfloat16)
        return t

    def _to_device(torch_tensor):
        return ttnn.from_torch(
            torch_tensor,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )

    def _empty_intermediate(tt_in):
        spec = ttnn._ttnn.operations.point_to_point.p2p_compute_intermediate_tensor_spec(
            tt_in, coord0, coord1, ttnn.Topology.Linear
        )
        return ttnn.from_torch(torch.zeros(tuple(spec.shape), dtype=torch.uint8), spec=spec, device=mesh_device)

    def _run(tt_in, tt_intermediate, tt_out):
        out = ttnn.point_to_point(
            tt_in,
            coord0,
            coord1,
            topology=ttnn.Topology.Linear,
            output_tensor=tt_out,
            intermediate_tensor=tt_intermediate,
        )
        return ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))

    # Keep both sets of buffers alive, so the second call cannot reuse the first call's addresses.
    in1_torch, in2_torch = _make_inputs(seed=0), _make_inputs(seed=1)
    tt_in1, tt_in2 = _to_device(in1_torch), _to_device(in2_torch)
    tt_mid1, tt_mid2 = _empty_intermediate(tt_in1), _empty_intermediate(tt_in2)
    tt_out1, tt_out2 = (_to_device(torch.zeros(multi_device_shape, dtype=torch.bfloat16)) for _ in range(2))
    for first, second in ((tt_in1, tt_in2), (tt_mid1, tt_mid2), (tt_out1, tt_out2)):
        assert first.buffer_address() != second.buffer_address()

    out1_torch = _run(tt_in1, tt_mid1, tt_out1)
    entries = mesh_device.num_program_cache_entries()
    assert entries > 0, "program cache is off; the second call would not test a cache hit"
    out2_torch = _run(tt_in2, tt_mid2, tt_out2)
    assert mesh_device.num_program_cache_entries() == entries, "second call was not a program-cache hit"

    assert_equal(in1_torch[idx_start0:idx_end0, :, :, :], out1_torch[idx_start1:idx_end1, :, :, :])
    assert_equal(in2_torch[idx_start0:idx_end0, :, :, :], out2_torch[idx_start1:idx_end1, :, :, :])


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("row_bytes", [16, 32, 48, 64, 96, 128])
@pytest.mark.parametrize("rows", [3, 8, 16])
def test_point_to_point_small_row_major_rows(mesh_device, dtype, row_bytes, rows):
    # Row sizes below and around the 64 B DRAM alignment.
    width = row_bytes // torch.tensor([], dtype=dtype).element_size()
    test_point_to_point(mesh_device, ((1, 1, rows, width), ((0, 0), (0, 1)), ttnn.ROW_MAJOR_LAYOUT), dtype)


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
def test_point_to_point_out_of_place_after_in_place_cache(mesh_device):
    # Regression test for issue #63643: in-place (output_tensor == input_tensor) and out-of-place
    # cross-device point_to_point calls with identical specs must occupy distinct program-cache
    # entries so neither reuses the other's receiver writer slot binding.
    shape, coords = ((1, 1, 32, 64), ((0, 0), (0, 1)))
    coord0, coord1 = (ttnn.MeshCoordinate(c) for c in coords)

    devices = prod(list(mesh_device.shape))
    multi_device_shape = tuple(s * (devices if i == 0 else 1) for i, s in enumerate(shape))
    lcoord0, lcoord1 = (_linear_coord(c, list(mesh_device.shape)) for c in coords)
    idx_start0, idx_end0 = lcoord0 * shape[0], (lcoord0 + 1) * shape[0]
    idx_start1, idx_end1 = lcoord1 * shape[0], (lcoord1 + 1) * shape[0]

    def _to_device(torch_tensor):
        return ttnn.from_torch(
            torch_tensor,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )

    torch.manual_seed(0)
    x_torch = torch.randn(multi_device_shape, dtype=torch.bfloat16)
    x = _to_device(x_torch)
    ttnn.point_to_point(x, coord0, coord1, topology=ttnn.Topology.Linear, output_tensor=x)
    x_after = ttnn.to_torch(x, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    assert_equal(x_torch[idx_start0:idx_end0, :, :, :], x_after[idx_start1:idx_end1, :, :, :])
    entries_after_in_place = mesh_device.num_program_cache_entries()

    y_torch = torch.randn(multi_device_shape, dtype=torch.bfloat16)
    z_torch = torch.zeros(multi_device_shape, dtype=torch.bfloat16)
    y = _to_device(y_torch)
    z = _to_device(z_torch)
    ttnn.point_to_point(y, coord0, coord1, topology=ttnn.Topology.Linear, output_tensor=z)
    entries_after_out_of_place = mesh_device.num_program_cache_entries()
    assert entries_after_out_of_place > entries_after_in_place

    y_after = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    z_after = ttnn.to_torch(z, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    assert_equal(y_torch, y_after)
    assert_equal(y_torch[idx_start0:idx_end0, :, :, :], z_after[idx_start1:idx_end1, :, :, :])

    # Run a second in-place call while the out-of-place entry is cached to verify the in-place
    # cache entry is hit and does not bind into the out-of-place slot.
    w_torch = torch.randn(multi_device_shape, dtype=torch.bfloat16)
    w = _to_device(w_torch)
    ttnn.point_to_point(w, coord0, coord1, topology=ttnn.Topology.Linear, output_tensor=w)
    assert mesh_device.num_program_cache_entries() == entries_after_out_of_place
    w_after = ttnn.to_torch(w, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    assert_equal(w_torch[idx_start0:idx_end0, :, :, :], w_after[idx_start1:idx_end1, :, :, :])


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
def test_point_to_point_rejects_aliased_intermediate(mesh_device, expect_error):
    # Verify intermediate_tensor buffer aliasing with input_tensor or output_tensor is rejected
    # consistently on both cold (cache-miss) and warm (cache-hit) calls.
    shape, coords = ((1, 1, 32, 96), ((0, 0), (0, 1)))
    coord0, coord1 = (ttnn.MeshCoordinate(c) for c in coords)
    devices = prod(list(mesh_device.shape))
    multi_device_shape = tuple(s * (devices if i == 0 else 1) for i, s in enumerate(shape))

    def _to_device(torch_tensor):
        return ttnn.from_torch(
            torch_tensor,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )

    tt_in = _to_device(torch.zeros(multi_device_shape, dtype=torch.bfloat16))
    tt_out = _to_device(torch.zeros(multi_device_shape, dtype=torch.bfloat16))
    spec = ttnn._ttnn.operations.point_to_point.p2p_compute_intermediate_tensor_spec(
        tt_in, coord0, coord1, ttnn.Topology.Linear
    )
    tt_mid = ttnn.from_torch(torch.zeros(tuple(spec.shape), dtype=torch.uint8), spec=spec, device=mesh_device)

    def _p2p(mid):
        return ttnn.point_to_point(
            tt_in,
            coord0,
            coord1,
            topology=ttnn.Topology.Linear,
            output_tensor=tt_out,
            intermediate_tensor=mid,
        )

    entries_before = mesh_device.num_program_cache_entries()
    with expect_error(RuntimeError, "Intermediate tensor must not alias input tensor buffer"):
        _p2p(tt_in)
    with expect_error(RuntimeError, "Intermediate tensor must not alias output tensor buffer"):
        _p2p(tt_out)
    assert mesh_device.num_program_cache_entries() == entries_before

    # Prime the program cache with a valid non-aliased call, then verify both checks still fail on
    # the warm (cache-hit) path.
    _p2p(tt_mid)
    assert mesh_device.num_program_cache_entries() > entries_before

    with expect_error(RuntimeError, "Intermediate tensor must not alias input tensor buffer"):
        _p2p(tt_in)
    with expect_error(RuntimeError, "Intermediate tensor must not alias output tensor buffer"):
        _p2p(tt_out)
