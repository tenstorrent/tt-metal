# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import torch

import ttnn


@pytest.mark.parametrize("height", [7])
@pytest.mark.parametrize("width", [3])
def test_as_tensor(device, height, width):
    torch_input_tensor = torch.rand((height, width), dtype=torch.bfloat16)

    memory_config = ttnn.L1_MEMORY_CONFIG
    tensor = ttnn.as_tensor(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)

    torch_output_tensor = ttnn.to_torch(tensor)
    assert torch.allclose(torch_input_tensor, torch_output_tensor)


@pytest.mark.parametrize("height", [2**15])
@pytest.mark.parametrize("width", [2**16])
def test_allocate_large_tensor(device, height, width):
    memory_config = ttnn.DRAM_MEMORY_CONFIG

    reshard_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, height, width]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        memory_config,
    )


@pytest.mark.parametrize("height", [7])
@pytest.mark.parametrize("width", [3])
def test_as_tensor_with_cache(tmp_path, device, height, width):
    torch_input_tensor = torch.rand((height, width), dtype=torch.float32)

    memory_config = ttnn.L1_MEMORY_CONFIG
    tensor = ttnn.as_tensor(
        torch_input_tensor,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
        cache_file_name=tmp_path / "cache_file",
    )
    assert tensor.dtype == ttnn.float32
    assert tensor.device() == device
    assert tensor.layout == ttnn.TILE_LAYOUT
    assert ttnn.get_memory_config(tensor) == memory_config

    tensor = ttnn.as_tensor(
        torch_input_tensor,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
        cache_file_name=tmp_path / "cache_file",
    )
    assert tensor.dtype == ttnn.float32
    assert tensor.device() == device
    assert tensor.layout == ttnn.TILE_LAYOUT
    assert ttnn.get_memory_config(tensor) == memory_config

    torch_output_tensor = ttnn.to_torch(tensor)
    assert torch.allclose(torch_input_tensor, torch_output_tensor)


AS_TENSOR_TILES = [
    pytest.param(ttnn.Tile((32, 32), transpose_tile=True), id="transposed_32x32"),
    pytest.param(ttnn.Tile((16, 32)), id="16x32"),
]


def _assert_tile(actual, expected):
    """Tile.__eq__ compares the shapes only, so the transpose flags are checked too."""
    assert actual == expected
    assert actual.transpose_within_face == expected.transpose_within_face
    assert actual.transpose_of_faces == expected.transpose_of_faces


@pytest.mark.parametrize("tile", AS_TENSOR_TILES)
def test_as_tensor_with_tile(device, tile):
    """as_tensor(tile=) passes the tile to from_torch: the tensor keeps the tile and its values."""
    torch_input_tensor = torch.rand((64, 96), dtype=torch.float32)
    tensor = ttnn.as_tensor(
        torch_input_tensor,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        tile=tile,
    )
    _assert_tile(tensor.tile, tile)
    assert torch.equal(ttnn.to_torch(tensor), torch_input_tensor)


@pytest.mark.parametrize("tile", AS_TENSOR_TILES)
def test_as_tensor_with_tile_and_cache(tmp_path, device, tile):
    """The cache file keeps the tile: a cache hit returns the saved tile and values, not the new input's."""
    torch_input_tensor = torch.rand((64, 96), dtype=torch.float32)
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=tmp_path / "cache_file",
        tile=tile,
    )

    created = ttnn.as_tensor(torch_input_tensor, **kwargs)
    _assert_tile(created.tile, tile)
    assert torch.equal(ttnn.to_torch(created), torch_input_tensor)
    assert len(list(tmp_path.iterdir())) == 1, "the cache miss should write one cache file"

    # A cache hit ignores the input, so the values and the tile must come from the file written above.
    loaded = ttnn.as_tensor(torch.zeros_like(torch_input_tensor), **kwargs)
    _assert_tile(loaded.tile, tile)
    assert torch.equal(ttnn.to_torch(loaded), torch_input_tensor)


def _height_sharded_l1(device):
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    shard_spec = ttnn.ShardSpec(shard_grid, (32, 96), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)


@pytest.mark.parametrize("tile", AS_TENSOR_TILES)
@pytest.mark.parametrize("hit_memory_config", ["l1_interleaved", "l1_height_sharded"])
def test_as_tensor_with_tile_cache_hit_moved(tmp_path, device, tile, hit_memory_config):
    """A cache hit that asks for another memory config than the file holds keeps the tile and the values."""
    torch_input_tensor = torch.rand((64, 96), dtype=torch.float32)
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        cache_file_name=tmp_path / "cache_file",
        tile=tile,
    )
    ttnn.as_tensor(torch_input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs)  # cache miss, in DRAM

    memory_config = ttnn.L1_MEMORY_CONFIG if hit_memory_config == "l1_interleaved" else _height_sharded_l1(device)
    loaded = ttnn.as_tensor(torch.zeros_like(torch_input_tensor), memory_config=memory_config, **kwargs)
    assert ttnn.get_memory_config(loaded) == memory_config
    _assert_tile(loaded.tile, tile)
    assert torch.equal(ttnn.to_torch(loaded), torch_input_tensor)


def test_as_tensor_cache_hit_applies_requested_memory_config(tmp_path, device):
    torch_input_tensor = torch.rand((64, 32), dtype=torch.float32)
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        cache_file_name=tmp_path / "cache_file",
    )

    dram_tensor = ttnn.as_tensor(torch_input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs)
    assert ttnn.get_memory_config(dram_tensor) == ttnn.DRAM_MEMORY_CONFIG

    # The second call hits the cache, so it ignores the zeros and still has to honor the requested config.
    l1_tensor = ttnn.as_tensor(torch.zeros_like(torch_input_tensor), memory_config=ttnn.L1_MEMORY_CONFIG, **kwargs)
    assert ttnn.get_memory_config(l1_tensor) == ttnn.L1_MEMORY_CONFIG
    assert torch.allclose(ttnn.to_torch(l1_tensor), torch_input_tensor)


def test_as_tensor_cache_hit_rebuilds_on_shape_change(tmp_path, device):
    cache_file_name = tmp_path / "cache_file"
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_file_name,
    )
    ttnn.as_tensor(torch.rand((64, 32), dtype=torch.float32), **kwargs)

    torch_input_tensor = torch.rand((32, 64), dtype=torch.float32)
    tensor = ttnn.as_tensor(torch_input_tensor, **kwargs)
    assert tuple(tensor.shape) == (32, 64)
    assert torch.equal(ttnn.to_torch(tensor), torch_input_tensor)


def test_as_tensor_cache_hit_rebuilds_on_rank_change(tmp_path, device):
    cache_file_name = tmp_path / "cache_file"
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_file_name,
    )
    ttnn.as_tensor(torch.rand((64, 32), dtype=torch.float32), **kwargs)

    torch_input_tensor = torch.rand((1, 64, 32), dtype=torch.float32)
    tensor = ttnn.as_tensor(torch_input_tensor, **kwargs)
    assert tuple(tensor.shape) == (1, 64, 32)
    assert torch.equal(ttnn.to_torch(tensor), torch_input_tensor)


def test_as_tensor_cache_hit_rebuilds_tile_on_device(tmp_path, device):
    cache_file_name = tmp_path / "cache_file"
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        cache_file_name=cache_file_name,
    )
    ttnn.as_tensor(torch.rand((4, 8), dtype=torch.float32), **kwargs)

    torch_input_tensor = torch.rand((2, 2), dtype=torch.float32)
    tensor = ttnn.as_tensor(torch_input_tensor, **kwargs)
    assert tuple(tensor.shape) == (2, 2)
    assert torch.equal(ttnn.to_torch(tensor), torch_input_tensor)


def test_as_tensor_cache_hit_keeps_matching_shape(tmp_path, device):
    cache_file_name = tmp_path / "cache_file"
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_file_name,
    )
    torch_input_tensor = torch.rand((64, 32), dtype=torch.float32)
    created = ttnn.as_tensor(torch_input_tensor, **kwargs)
    assert tuple(created.shape) == (64, 32)
    cache_path = next(tmp_path.iterdir())
    mtime = cache_path.stat().st_mtime_ns

    # A same-shape call must still hit the cache instead of overwriting it.
    loaded = ttnn.as_tensor(torch.zeros_like(torch_input_tensor), **kwargs)
    assert tuple(loaded.shape) == (64, 32)
    assert torch.equal(ttnn.to_torch(loaded), torch_input_tensor)
    assert cache_path.stat().st_mtime_ns == mtime


def test_as_tensor_cache_hit_applies_requested_sharded_memory_config(tmp_path, device):
    torch_input_tensor = torch.rand((64, 32), dtype=torch.float32)
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        cache_file_name=tmp_path / "cache_file",
    )

    dram_tensor = ttnn.as_tensor(torch_input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs)
    assert ttnn.get_memory_config(dram_tensor) == ttnn.DRAM_MEMORY_CONFIG

    shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))])
    shard_spec = ttnn.ShardSpec(shard_grid, (32, 32), ttnn.ShardOrientation.ROW_MAJOR)
    sharded_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    sharded_tensor = ttnn.as_tensor(torch.zeros_like(torch_input_tensor), memory_config=sharded_l1, **kwargs)
    assert ttnn.get_memory_config(sharded_tensor) == sharded_l1
    assert torch.allclose(ttnn.to_torch(sharded_tensor), torch_input_tensor)


@pytest.mark.parametrize("height", [7])
@pytest.mark.parametrize("width", [3])
def test_as_tensor_with_cache_local_dump(tmp_path, device, height, width):
    torch_input_tensor = torch.rand((height, width), dtype=torch.float32)

    memory_config = ttnn.L1_MEMORY_CONFIG
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
        cache_file_name=tmp_path / "cache_file",
        cache_dump_mode=ttnn.DumpTensorMode.LOCAL,
    )
    ttnn.as_tensor(torch_input_tensor, **kwargs)
    cached = list(tmp_path.iterdir())
    assert len(cached) == 1 and cached[0].suffix == ".tensorbin", "the dump should publish one cache file, no temp file"

    # A cache hit ignores the input, so the values must come from the file written above.
    tensor = ttnn.as_tensor(torch.zeros_like(torch_input_tensor), **kwargs)
    assert tensor.device() == device
    assert torch.allclose(torch_input_tensor, ttnn.to_torch(tensor))


def test_as_tensor_local_dump_cleans_up_on_failure(tmp_path, monkeypatch, expect_error):
    def failing_dump(file_name, tensor, mode):
        with open(file_name, "wb") as f:
            f.write(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(ttnn._ttnn.tensor, "dump_tensor_flatbuffer", failing_dump)
    with expect_error(RuntimeError, "disk full"):
        ttnn.as_tensor(
            torch.rand((7, 3), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            cache_file_name=tmp_path / "cache_file",
            cache_dump_mode=ttnn.DumpTensorMode.LOCAL,
        )
    assert list(tmp_path.iterdir()) == [], "a failed dump must not leave a temp or partial cache file behind"


@pytest.fixture
def cache_with_failing_load(tmp_path, monkeypatch):
    kwargs = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, cache_file_name=tmp_path / "cache_file")
    ttnn.as_tensor(torch.rand((7, 3), dtype=torch.float32), **kwargs)
    (cache_path,) = tmp_path.iterdir()

    real_load = ttnn._ttnn.tensor.load_tensor_flatbuffer

    def failing_load(*args, **kwargs):
        raise RuntimeError("read error")

    monkeypatch.setattr(ttnn._ttnn.tensor, "load_tensor_flatbuffer", failing_load)
    return kwargs, cache_path, real_load


def test_as_tensor_cache_load_failure_raises_and_keeps_file_without_repair(cache_with_failing_load, expect_error):
    kwargs, cache_path, _ = cache_with_failing_load
    good_bytes = cache_path.read_bytes()
    with ttnn.as_tensor_cache_repair(False):
        with expect_error(RuntimeError, "read error"):
            ttnn.as_tensor(torch.zeros((7, 3), dtype=torch.float32), **kwargs)
    assert cache_path.read_bytes() == good_bytes


def test_as_tensor_cache_repair_scope_restores_previous_setting(expect_error):
    with ttnn.as_tensor_cache_repair(False):
        with ttnn.as_tensor_cache_repair(True):
            assert ttnn.operations.core._as_tensor_cache_repair
        assert not ttnn.operations.core._as_tensor_cache_repair
    assert ttnn.operations.core._as_tensor_cache_repair
    with expect_error(ValueError, "boom"):
        with ttnn.as_tensor_cache_repair(False):
            raise ValueError("boom")
    assert ttnn.operations.core._as_tensor_cache_repair


def test_as_tensor_cache_load_failure_regenerates_file_with_repair(cache_with_failing_load, monkeypatch):
    kwargs, cache_path, real_load = cache_with_failing_load
    replacement = torch.rand((7, 3), dtype=torch.float32)
    tensor = ttnn.as_tensor(replacement, **kwargs)
    assert torch.equal(ttnn.to_torch(tensor), replacement)
    monkeypatch.setattr(ttnn._ttnn.tensor, "load_tensor_flatbuffer", real_load)  # read it back with the real loader
    assert torch.equal(ttnn.to_torch(ttnn.load_tensor(cache_path)), replacement)


def test_as_tensor_cache_hit_without_source_tensor(tmp_path):
    kwargs = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, cache_file_name=tmp_path / "cache_file")
    source = torch.rand(7, 3)
    ttnn.as_tensor(source, **kwargs)

    assert torch.equal(ttnn.to_torch(ttnn.as_tensor(None, **kwargs)), source)


def test_as_tensor_shape_mismatch_keeps_cache_without_repair(tmp_path, expect_error):
    kwargs = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, cache_file_name=tmp_path / "cache_file")
    ttnn.as_tensor(torch.rand(7, 3), **kwargs)
    (cache_path,) = tmp_path.iterdir()
    original = cache_path.read_bytes()

    with ttnn.as_tensor_cache_repair(False):
        with expect_error(RuntimeError, "holds shape"):
            ttnn.as_tensor(torch.rand(3, 7), **kwargs)

    assert cache_path.read_bytes() == original


def test_as_tensor_cache_hit_keeps_file_when_preprocess_changes_shape(tmp_path):
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        preprocess=lambda tensor: tensor.T.contiguous(),
        cache_file_name=tmp_path / "cache_file",
    )
    source = torch.rand(7, 3)
    ttnn.as_tensor(source, **kwargs)
    (cache_path,) = tmp_path.iterdir()
    original = cache_path.read_bytes()

    # The file holds (3, 7) and the input is (7, 3): that difference comes from preprocess, so the hit is valid.
    with ttnn.as_tensor_cache_repair(False):
        loaded = ttnn.as_tensor(torch.zeros_like(source), **kwargs)

    assert torch.equal(ttnn.to_torch(loaded), source.T)
    assert cache_path.read_bytes() == original


@pytest.mark.parametrize("mesh_device", [pytest.param((1, 2), id="1x2_grid")], indirect=True)
def test_as_tensor_cache_hit_keeps_file_when_mesh_mapper_changes_shape(tmp_path, mesh_device):
    kwargs = dict(
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        cache_file_name=tmp_path / "cache_file",
    )
    source = torch.rand(64, 32)
    assert tuple(ttnn.as_tensor(source, **kwargs).shape) == (32, 32)
    (cache_path,) = tmp_path.iterdir()
    original = cache_path.read_bytes()

    # Each device holds (32, 32) and the input is (64, 32): that difference comes from the mapper, so the hit is valid.
    with ttnn.as_tensor_cache_repair(False):
        loaded = ttnn.as_tensor(torch.zeros_like(source), **kwargs)

    assert torch.equal(ttnn.to_torch(loaded, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)), source)
    assert cache_path.read_bytes() == original
