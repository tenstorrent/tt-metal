# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: gen_empty_like answers every rank ttnn.empty_like answers.

Up to Refinement 3 the op refused every input whose rank is not 4. This grid replays
ranks 0-8 (zero-volume dims included) x dtypes x layouts x memory configs x overrides
against ``ttnn.empty_like`` run on the same input (black box, public API) and compares
everything observable about the result: storage, logical and padded shape, dtype,
layout, tile, memory config (shard spec included), the full TensorSpec and the tensor
topology. Where stock raises, the op must raise the same exception class.

Host inputs: with ``device=`` the call is compared against stock. With no device, stock
crashes the process in this build (see test_gen_empty_like_host_tensor.py), so the
reference is the input's own spec (host in, host out).
"""

import pytest
import torch

import ttnn
from ttnn.operations.gen_empty_like import gen_empty_like

ALL_DTYPES = [
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.uint8,
    ttnn.uint16,
    ttnn.uint32,
    ttnn.int8,
    ttnn.int32,
]
INT_DTYPES = (ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int8, ttnn.int32)
BLOCK_FLOATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)
LAYOUTS = [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]

# The shapes of the issue ([50], [3,50], [2,3,50], [1,1,2,3,50]) plus ranks 0, 4, 6 and 8.
RANK_SHAPES = [
    (),
    (50,),
    (3, 50),
    (2, 3, 50),
    (2, 1, 4, 4),
    (1, 1, 2, 3, 50),
    (2, 1, 2, 1, 2, 31),
    (1, 1, 1, 1, 1, 1, 2, 64),
]
ZERO_VOLUME = [(0,), (0, 4), (2, 0, 4), (1, 1, 0, 32), (1, 2, 0, 3, 32), (2, 1, 1, 1, 0, 32)]

# Every rank folds to a (64, 128) matrix -- 2 x 4 tiles -- so every sharding scheme fits a 2-core grid.
SHARDABLE = [(64 * 128,), (64, 128), (2, 32, 128), (1, 2, 32, 128), (1, 1, 2, 32, 128), (1, 2, 1, 1, 32, 128)]


def _sharded(strategy, shard_shape, grid):
    return ttnn.create_sharded_memory_config(shard_shape, grid, strategy, use_height_and_width_as_shard_shape=True)


MEMORY_CONFIGS = {
    "dram": lambda: ttnn.DRAM_MEMORY_CONFIG,
    "l1": lambda: ttnn.L1_MEMORY_CONFIG,
    "l1_height": lambda: _sharded(ttnn.ShardStrategy.HEIGHT, (32, 128), ttnn.CoreGrid(x=2, y=1)),
    "l1_width": lambda: _sharded(ttnn.ShardStrategy.WIDTH, (64, 64), ttnn.CoreGrid(x=2, y=1)),
    "l1_block": lambda: _sharded(ttnn.ShardStrategy.BLOCK, (32, 64), ttnn.CoreGrid(x=2, y=2)),
}

_EXPECT = {}


@pytest.fixture(autouse=True)
def _bind_expect_error(expect_error):
    _EXPECT["fn"] = expect_error
    yield
    _EXPECT.clear()


def _torch_for(dtype, shape):
    if dtype in INT_DTYPES:
        return torch.ones(shape, dtype=torch.int32)
    return torch.ones(shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16)


def _make(device, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=None, **kw):
    return ttnn.from_torch(
        _torch_for(dtype, shape), dtype=dtype, layout=layout, device=device, memory_config=memory_config, **kw
    )


def _describe(t):
    on_device = t.storage_type() == ttnn.StorageType.DEVICE
    return {
        "storage": t.storage_type(),
        "shape": tuple(t.shape),
        "padded_shape": tuple(t.padded_shape),
        "dtype": t.dtype,
        "layout": t.layout,
        "tile": tuple(t.spec.tile.tile_shape),
        "memory_config": t.memory_config() if on_device else None,
        "topology": str(t.tensor_topology()),
    }


def _same_call(x, **kwargs):
    """Stock and the op on identical arguments: equal result, or the same error class."""
    try:
        expected = ttnn.empty_like(x, **kwargs)
    except Exception as e:  # noqa: BLE001 -- the class is compared below
        with _EXPECT["fn"](type(e), ""):
            gen_empty_like(x, **kwargs)
        return
    actual = gen_empty_like(x, **kwargs)
    assert _describe(actual) == _describe(expected), f"\nop:    {_describe(actual)}\nstock: {_describe(expected)}"
    assert actual.spec == expected.spec
    assert actual.tensor_topology() == expected.tensor_topology()
    if (
        actual.storage_type() == ttnn.StorageType.DEVICE
        and x.storage_type() == ttnn.StorageType.DEVICE
        and actual.spec.compute_packed_buffer_size_bytes() > 0
    ):
        assert actual.buffer_address() != x.buffer_address(), "result aliases the input"
    ttnn.deallocate(expected)
    ttnn.deallocate(actual)


def _rank_id(s):
    return f"rank{len(s)}_" + "x".join(map(str, s)) if s else "rank0"


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", ALL_DTYPES, ids=lambda d: str(d).split(".")[-1].lower())
@pytest.mark.parametrize("shape", RANK_SHAPES, ids=_rank_id)
def test_rank_dtype_layout(device, shape, dtype, layout):
    """Every rank x dtype x layout as the input, plus the dtype / layout overrides."""
    if dtype in BLOCK_FLOATS and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("stock cannot build a block-float ROW_MAJOR input (covered as an override below)")
    x = _make(device, shape, dtype, layout)
    _same_call(x)
    _same_call(x, dtype=ttnn.float32)
    _same_call(x, layout=ttnn.ROW_MAJOR_LAYOUT if layout == ttnn.TILE_LAYOUT else ttnn.TILE_LAYOUT)
    # Includes the pairs stock refuses (block float + ROW_MAJOR): same error class.
    _same_call(x, dtype=ttnn.bfloat8_b, layout=ttnn.ROW_MAJOR_LAYOUT)


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("shape", ZERO_VOLUME, ids=_rank_id)
def test_zero_volume_ranks(device, shape, layout):
    x = _make(device, shape, ttnn.bfloat16, layout)
    _same_call(x)
    _same_call(x, dtype=ttnn.int32, memory_config=ttnn.L1_MEMORY_CONFIG)


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("memory", list(MEMORY_CONFIGS))
@pytest.mark.parametrize("shape", SHARDABLE, ids=_rank_id)
def test_rank_memory_config(device, shape, memory, layout):
    """Every rank x DRAM / L1 interleaved / height / width / block sharded input, and every
    memory_config override (stock refuses rank-1 sharding the same way the op does)."""
    try:
        x = _make(device, shape, ttnn.bfloat16, layout, memory_config=MEMORY_CONFIGS[memory]())
    except Exception:  # noqa: BLE001 -- a placement stock cannot build as an input
        x = _make(device, shape, ttnn.bfloat16, layout, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _same_call(x)
    for target in MEMORY_CONFIGS.values():
        _same_call(x, memory_config=target())
    _same_call(x, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)


@pytest.mark.parametrize("shape", RANK_SHAPES + ZERO_VOLUME, ids=_rank_id)
def test_rank_mesh_topology(device, shape):
    """A tensor on every chip of the mesh (replicated, and sharded over the mesh when the rank
    has a dim to shard): the topology stock sets is carried over."""
    x = _make(device, shape, mesh_mapper=ttnn.ReplicateTensorToMesh(device))
    _same_call(x)
    _same_call(x, layout=ttnn.ROW_MAJOR_LAYOUT)
    if len(shape) >= 1 and shape[0] > 0:  # from_torch cannot split a zero-length dim over the mesh
        n = device.get_num_devices()
        full = (shape[0] * n,) + tuple(shape[1:])
        x = _make(device, full, mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0))
        _same_call(x)


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("shape", RANK_SHAPES + ZERO_VOLUME, ids=_rank_id)
def test_rank_host_input(device, shape, layout):
    """Host input of every rank: with device= compared against stock; with no device a host
    tensor of the input's spec (stock crashes on that form in this build)."""
    x = _make(None, shape, ttnn.bfloat16, layout)
    _same_call(x, device=device)
    _same_call(x, device=device, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
    saved = ttnn.GetDefaultDevice()
    ttnn.SetDefaultDevice(None)
    try:
        y = gen_empty_like(x)
        assert y.storage_type() == ttnn.StorageType.HOST
        assert y.spec == x.spec
        assert tuple(y.shape) == tuple(shape)
        y = gen_empty_like(x, dtype=ttnn.int32)
        assert y.storage_type() == ttnn.StorageType.HOST
        assert tuple(y.shape) == tuple(shape) and y.dtype == ttnn.int32
    finally:
        ttnn.SetDefaultDevice(saved)


def test_rank_fastpath_alternation(device):
    """The last-spec fast path never hands one rank's spec to another rank's input."""
    xs = [_make(device, s) for s in RANK_SHAPES]
    for _ in range(2):
        for x in xs:
            y = gen_empty_like(x)
            assert y.spec == x.spec
            ttnn.deallocate(y)
