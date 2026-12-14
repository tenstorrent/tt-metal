# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np
import pytest
import torch

import ttnn

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("TT_METAL_SLOW_DISPATCH_MODE")), reason="write_tensor_regions needs fast dispatch"
)

ROWS, WIDTH = 64, 32


def _zeros_on_mesh(mesh_device):
    rows, cols = tuple(mesh_device.shape)
    return ttnn.from_torch(
        torch.zeros(rows, cols, ROWS, WIDTH, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(0, 1)),
    )


@pytest.mark.parametrize("column_slice", [False, True], ids=["contiguous", "column_slice"])
@pytest.mark.parametrize("blocking", [False, True], ids=["async", "blocking"])
@pytest.mark.parametrize("mesh_device", [(1, 1), (2, 2)], indirect=True)
def test_copy_host_to_device_tensor_regions_writes_each_region_to_its_device(mesh_device, blocking, column_slice):
    """column_slice writes the middle WIDTH columns of wider rows, one row per page."""
    rows, cols = tuple(mesh_device.shape)
    tensor = _zeros_on_mesh(mesh_device)
    gen = np.random.default_rng(0)
    want = torch.zeros(rows, cols, ROWS, WIDTH, dtype=torch.int16)
    writes = []
    for r in range(rows):
        for c in range(cols):
            for first, n in ((1 + r + 2 * c, 3), (40, 2)):  # two regions on each device in one call
                data = gen.integers(0, 1 << 15, (n, 3 * WIDTH), dtype=np.uint16)
                data = data[:, WIDTH : 2 * WIDTH] if column_slice else np.ascontiguousarray(data[:, :WIDTH])
                writes.append((ttnn.MeshCoordinate(r, c), first * WIDTH * 2, data))
                want[r, c, first : first + n] = torch.from_numpy(data.view(np.int16))

    ttnn.copy_host_to_device_tensor_regions(tensor, writes, blocking=blocking)

    composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(rows, cols), dims=(0, 1))
    got = ttnn.to_torch(tensor, mesh_composer=composer).view(torch.int16)
    assert torch.equal(got, want)


def test_copy_host_to_device_tensor_regions_refuses_a_region_past_the_shard(mesh_device, expect_error):
    """The refused write's graph scope ends aborted, so the next write is not recorded inside it."""
    tensor = _zeros_on_mesh(mesh_device)
    data = np.zeros((2, WIDTH), dtype=np.uint16)
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        with expect_error(RuntimeError, "exceeds the shard size"):
            ttnn.copy_host_to_device_tensor_regions(tensor, [(ttnn.MeshCoordinate(0, 0), (ROWS - 1) * WIDTH * 2, data)])
        ttnn.copy_host_to_device_tensor_regions(tensor, [(ttnn.MeshCoordinate(0, 0), 0, data)])
    finally:
        graph = ttnn.graph.end_graph_capture()
    ends = [
        n["params"].get("aborted")
        for n in graph
        if n["node_type"] == "function_end"
        and n["params"]["name"] == "ttnn::experimental::region_write::write_tensor_regions"
    ]
    assert ends == ["true", None]


@pytest.mark.parametrize(
    "byte_offset, data",
    [
        (2, np.zeros((1, WIDTH), np.uint16)),
        (0, np.zeros((1, WIDTH // 2), np.uint16)),
        (0, np.zeros((2, WIDTH), np.uint16)[:, : WIDTH // 2]),
    ],
    ids=["offset", "size", "column_slice_row"],
)
def test_copy_host_to_device_tensor_regions_refuses_a_region_that_is_not_whole_pages(
    mesh_device, expect_error, byte_offset, data
):
    tensor = _zeros_on_mesh(mesh_device)
    with expect_error(RuntimeError, "not whole pages"):
        ttnn.copy_host_to_device_tensor_regions(tensor, [(ttnn.MeshCoordinate(0, 0), byte_offset, data)])


def test_copy_host_to_device_tensor_regions_refuses_rows_that_are_not_contiguous(mesh_device, expect_error):
    tensor = _zeros_on_mesh(mesh_device)
    data = np.zeros((WIDTH, 2), dtype=np.uint16).T
    with expect_error(RuntimeError, "2-D array of contiguous rows"):
        ttnn.copy_host_to_device_tensor_regions(tensor, [(ttnn.MeshCoordinate(0, 0), 0, data)])


def test_copy_host_to_device_tensor_regions_refuses_a_sharded_tensor(mesh_device, expect_error):
    sharded = ttnn.create_sharded_memory_config(
        (ROWS, WIDTH), ttnn.CoreGrid(y=1, x=1), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )
    tensor = ttnn.from_torch(
        torch.zeros(1, 1, ROWS, WIDTH, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=sharded,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    with expect_error(RuntimeError, "interleaved buffers only"):
        ttnn.copy_host_to_device_tensor_regions(
            tensor, [(ttnn.MeshCoordinate(0, 0), 0, np.zeros((1, WIDTH), np.uint16))]
        )


def test_copy_host_to_device_tensor_regions_refuses_a_coordinate_outside_the_tensor(mesh_device, expect_error):
    tensor = _zeros_on_mesh(mesh_device)
    rows, cols = tuple(mesh_device.shape)
    data = np.zeros((1, WIDTH), dtype=np.uint16)
    with expect_error(RuntimeError, "is not a device of this tensor"):
        ttnn.copy_host_to_device_tensor_regions(tensor, [(ttnn.MeshCoordinate(rows, cols), 0, data)])


def test_copy_host_to_device_tensor_regions_skips_empty_writes(mesh_device):
    tensor = _zeros_on_mesh(mesh_device)
    ttnn.copy_host_to_device_tensor_regions(tensor, [])
    ttnn.copy_host_to_device_tensor_regions(tensor, [(ttnn.MeshCoordinate(0, 0), 0, np.zeros((0, WIDTH), np.uint16))])
    rows, cols = tuple(mesh_device.shape)
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(rows, cols), dims=(0, 1))
    assert not ttnn.to_torch(tensor, mesh_composer=composer).any()
