# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""
Roundtrip tests for overlapped tensor serialization
(dump_overlapped_tensors / load_overlapped_tensors).

Views are ttnn.OverlappedTensor metadata over one fused buffer. Dump and load
must preserve that metadata and the fused bytes.
"""

import pytest
import torch

import ttnn

NUM_DEVICES_4x2 = 4 * 2


def _core_range_set_eq(a: ttnn.CoreRangeSet, b: ttnn.CoreRangeSet) -> bool:
    """Compare two CoreRangeSets by their sorted range tuples."""

    def _key(crs):
        return sorted((r.start.x, r.start.y, r.end.x, r.end.y) for r in crs.ranges())

    return _key(a) == _key(b)


def _assert_overlapped_metadata_eq(original: ttnn.OverlappedTensor, loaded: ttnn.OverlappedTensor, key: str | int):
    """Assert all metadata fields of two OverlappedTensor views match."""
    assert (
        original.tensor_shape == loaded.tensor_shape
    ), f"view[{key}] tensor_shape: {original.tensor_shape} != {loaded.tensor_shape}"
    assert (
        original.shard_shape == loaded.shard_shape
    ), f"view[{key}] shard_shape: {original.shard_shape} != {loaded.shard_shape}"
    assert _core_range_set_eq(original.core_range_set, loaded.core_range_set), f"view[{key}] core_range_set mismatch"
    assert original.dtype == loaded.dtype, f"view[{key}] dtype: {original.dtype} != {loaded.dtype}"
    assert (
        original.tile_shape == loaded.tile_shape
    ), f"view[{key}] tile_shape: {original.tile_shape} != {loaded.tile_shape}"
    assert (
        original.byte_offset == loaded.byte_offset
    ), f"view[{key}] byte_offset: {original.byte_offset} != {loaded.byte_offset}"
    assert (
        original.total_size == loaded.total_size
    ), f"view[{key}] total_size: {original.total_size} != {loaded.total_size}"


def _assert_views_roundtrip(views, loaded):
    assert len(loaded) == len(views)
    assert set(loaded.keys()) == set(views.keys())
    for name in views:
        _assert_overlapped_metadata_eq(views[name], loaded[name], name)
    name = next(iter(views))
    orig_torch = ttnn.to_torch(views[name].fused_tensor)
    loaded_torch = ttnn.to_torch(loaded[name].fused_tensor)
    assert orig_torch.shape == loaded_torch.shape
    assert torch.equal(orig_torch, loaded_torch)


def _fused_tensor(device, seed, shape=(1, 1, 1, 1024), mesh_mapper=None):
    # Raw byte container. View shapes passed by callers are metadata, not this buffer's shape.
    numel = 1
    for dim in shape:
        numel *= dim
    data = torch.arange(numel, dtype=torch.int32).reshape(shape) + seed
    return ttnn.from_torch(
        data,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        mesh_mapper=mesh_mapper,
    )


def _view(
    fused,
    tensor_shape,
    shard_shape,
    core_range_set,
    dtype,
    tile_shape=(32, 32),
    byte_offset=0,
    total_size=0,
):
    return ttnn.OverlappedTensor(
        fused_tensor=fused,
        tensor_shape=tensor_shape,
        shard_shape=shard_shape,
        core_range_set=core_range_set,
        dtype=dtype,
        tile_shape=tile_shape,
        byte_offset=byte_offset,
        total_size=total_size,
    )


def _cores(x_end, y_end, x_start=0, y_start=0):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x_start, y_start), ttnn.CoreCoord(x_end, y_end))})


@pytest.mark.parametrize("dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16])
def test_overlapped_tensor_roundtrip_single_lane(tmp_path, device, dtype):
    """Roundtrip: two sub-tensors on same cores, single lane."""
    crs = _cores(3, 3)
    fused = _fused_tensor(device, seed=0)
    views = {
        "t1": _view(fused, (512, 512), (512, 32), crs, dtype, byte_offset=0, total_size=2048),
        "t2": _view(fused, (256, 512), (256, 32), crs, dtype, byte_offset=2048, total_size=2048),
    }

    file_name = str(tmp_path / "single_lane.overlappedtensorbin")
    ttnn._ttnn.tensor.dump_overlapped_tensors(file_name, views)
    loaded = ttnn._ttnn.tensor.load_overlapped_tensors(file_name)
    _assert_views_roundtrip(views, loaded)


@pytest.mark.parametrize("dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16])
def test_overlapped_tensor_roundtrip_multi_lane(tmp_path, device, dtype):
    """Roundtrip: two lanes with different core ranges, primary dtype parameterized."""
    fused = _fused_tensor(device, seed=42)
    views = {
        "primary": _view(fused, (512, 512), (512, 32), _cores(3, 3), dtype, byte_offset=0, total_size=2048),
        "bf16": _view(
            fused,
            (128, 128),
            (128, 32),
            _cores(7, 0, x_start=4),
            dtype,
            byte_offset=2048,
            total_size=1024,
        ),
    }

    file_name = str(tmp_path / "multi_lane.overlappedtensorbin")
    ttnn._ttnn.tensor.dump_overlapped_tensors(file_name, views)
    loaded = ttnn._ttnn.tensor.load_overlapped_tensors(file_name)
    _assert_views_roundtrip(views, loaded)


@pytest.mark.parametrize("dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16])
def test_overlapped_tensor_roundtrip_to_device(tmp_path, device, dtype):
    """Roundtrip with load-to-device: loads directly onto device."""
    crs = _cores(3, 3)
    fused = _fused_tensor(device, seed=7)
    views = {"t1": _view(fused, (256, 512), (256, 32), crs, dtype, byte_offset=0, total_size=2048)}

    file_name = str(tmp_path / "to_device.overlappedtensorbin")
    ttnn._ttnn.tensor.dump_overlapped_tensors(file_name, views)
    loaded = ttnn._ttnn.tensor.load_overlapped_tensors(file_name, device=device)
    assert loaded["t1"].fused_tensor.is_allocated()
    _assert_views_roundtrip(views, loaded)


@pytest.mark.parametrize("dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16])
def test_overlapped_tensor_roundtrip_height_sharded(tmp_path, device, dtype):
    """Roundtrip a view whose shard is a row slice of the logical tensor."""
    crs = _cores(3, 3)
    fused = _fused_tensor(device, seed=13)
    views = {"t1": _view(fused, (512, 256), (32, 256), crs, dtype, byte_offset=0, total_size=2048)}

    file_name = str(tmp_path / "height_sharded.overlappedtensorbin")
    ttnn._ttnn.tensor.dump_overlapped_tensors(file_name, views)
    loaded = ttnn._ttnn.tensor.load_overlapped_tensors(file_name)
    _assert_views_roundtrip(views, loaded)


@pytest.mark.parametrize("dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16])
def test_overlapped_tensor_roundtrip_mixed_tiles(tmp_path, device, dtype):
    """Roundtrip views with 32x32 and 1x32 tiles."""
    fused = _fused_tensor(device, seed=99)
    views = {
        "main": _view(
            fused, (256, 512), (256, 32), _cores(3, 3), dtype, tile_shape=(32, 32), byte_offset=0, total_size=2048
        ),
        "gamma": _view(
            fused,
            (1, 32),
            (1, 32),
            _cores(4, 0, x_start=4),
            dtype,
            tile_shape=(1, 32),
            byte_offset=2048,
            total_size=64,
        ),
    }

    file_name = str(tmp_path / "mixed_tiles.overlappedtensorbin")
    ttnn._ttnn.tensor.dump_overlapped_tensors(file_name, views)
    loaded = ttnn._ttnn.tensor.load_overlapped_tensors(file_name)
    _assert_views_roundtrip(views, loaded)


@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}],
    indirect=True,
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16])
@pytest.mark.skipif(
    ttnn.get_num_devices() < NUM_DEVICES_4x2, reason=f"Requires at least {NUM_DEVICES_4x2} devices (4x2 mesh)"
)
def test_overlapped_tensor_roundtrip_tp_4x2(tmp_path, bh_2d_mesh_device, dtype):
    """Roundtrip a mesh-sharded fused buffer; each device keeps its own bytes."""
    mesh = bh_2d_mesh_device
    if mesh.shape[0] * mesh.shape[1] < NUM_DEVICES_4x2:
        pytest.skip(f"Test requires 4x2 mesh ({NUM_DEVICES_4x2} devices)")

    submesh = mesh.create_submesh(ttnn.MeshShape((4, 2)))
    mesh_rows, mesh_cols = 4, 2
    crs = _cores(3, 3)
    fused = _fused_tensor(
        submesh,
        seed=42,
        shape=(1, 1, mesh_rows, mesh_cols * 64),
        mesh_mapper=ttnn.ShardTensor2dMesh(submesh, mesh_shape=(mesh_rows, mesh_cols), dims=(2, 3)),
    )
    views = {
        "t1": _view(fused, (512, 512), (512, 32), crs, dtype, byte_offset=0, total_size=2048),
        "t2": _view(fused, (256, 1024), (256, 32), crs, dtype, byte_offset=2048, total_size=2048),
    }

    file_name = str(tmp_path / "tp_4x2.overlappedtensorbin")
    ttnn._ttnn.tensor.dump_overlapped_tensors(file_name, views)
    loaded = ttnn._ttnn.tensor.load_overlapped_tensors(file_name, device=submesh)
    for name in views:
        _assert_overlapped_metadata_eq(views[name], loaded[name], name)
    assert loaded["t1"].fused_tensor.is_allocated()

    orig_shards = ttnn.get_device_tensors(views["t1"].fused_tensor)
    loaded_shards = ttnn.get_device_tensors(loaded["t1"].fused_tensor)
    assert len(orig_shards) == len(loaded_shards) == mesh_rows * mesh_cols
    for dev_idx, (orig_shard, loaded_shard) in enumerate(zip(orig_shards, loaded_shards)):
        assert torch.equal(ttnn.to_torch(orig_shard), ttnn.to_torch(loaded_shard)), f"Data mismatch on device {dev_idx}"

    ttnn.close_mesh_device(submesh)
