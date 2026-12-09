# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2: gen_empty_like answers every call ttnn.empty_like answers.

Each case runs the native op (black box, public API) and gen_empty_like on the
same input and compares everything observable about the result: storage, logical
and padded shape, dtype, layout, tile, memory config (shard spec included),
full TensorSpec, tensor topology, and a fresh buffer. Where the native op raises,
gen_empty_like must raise the same exception class.

Covers (a) every call form of ttnn_unit_test_refusals.md / the ttnn unit tests
that call ttnn.empty_like (test_creation.py, test_binary_backward_device_op.py),
and (b) a systematic grid of the documented surface: dtype x layout, ranks 0-8,
zero volume (ranks other than 4 refused per the golden rank contract), DRAM / L1 interleaved, height / width / block sharded, every keyword
override, host input with ``device=``, and the error forms.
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
BLOCK_FLOATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)
LAYOUTS = [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]

# The repo's expect_error fixture, made reachable from the module-level comparison helper.
_EXPECT = {}


@pytest.fixture(autouse=True)
def _bind_expect_error(expect_error):
    _EXPECT["fn"] = expect_error
    yield
    _EXPECT.clear()


def _sharded(strategy, shard_shape, grid):
    return ttnn.create_sharded_memory_config(shard_shape, grid, strategy, use_height_and_width_as_shard_shape=True)


# Shape (1, 1, 64, 128): 2 x 4 tiles, every scheme on a 2-core grid.
SHARD_SHAPE = (1, 1, 64, 128)
MEMORY_CONFIGS = {
    "dram_interleaved": lambda: ttnn.DRAM_MEMORY_CONFIG,
    "l1_interleaved": lambda: ttnn.L1_MEMORY_CONFIG,
    "l1_height_sharded": lambda: _sharded(ttnn.ShardStrategy.HEIGHT, (32, 128), ttnn.CoreGrid(x=2, y=1)),
    "l1_width_sharded": lambda: _sharded(ttnn.ShardStrategy.WIDTH, (64, 64), ttnn.CoreGrid(x=2, y=1)),
    "l1_block_sharded": lambda: _sharded(ttnn.ShardStrategy.BLOCK, (32, 64), ttnn.CoreGrid(x=2, y=2)),
}


def _torch_for(dtype, shape):
    if dtype in (ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int8, ttnn.int32):
        return torch.ones(shape, dtype=torch.int32)
    if dtype == ttnn.float32:
        return torch.ones(shape, dtype=torch.float32)
    return torch.ones(shape, dtype=torch.bfloat16)


def _make(device, shape=(2, 1, 4, 4), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=None, **kw):
    return ttnn.from_torch(
        _torch_for(dtype, shape),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config if device is not None else None,
        **kw,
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


def _same_call(x=None, **kwargs):
    """Run stock and the op with identical arguments; compare result or error class.

    ``x`` positional; pass ``tensor=`` instead to exercise the keyword form."""
    args = () if x is None else (x,)
    x = kwargs["tensor"] if x is None else x
    try:
        expected = ttnn.empty_like(*args, **kwargs)
        stock_error = None
    except Exception as e:  # noqa: BLE001 -- we compare the class below
        expected, stock_error = None, e

    if stock_error is not None:
        with _EXPECT["fn"](type(stock_error), ""):
            gen_empty_like(*args, **kwargs)
        return None

    actual = gen_empty_like(*args, **kwargs)
    assert isinstance(actual, ttnn.Tensor)
    assert _describe(actual) == _describe(expected), f"\nop:    {_describe(actual)}\nstock: {_describe(expected)}"
    assert actual.spec == expected.spec
    assert actual.tensor_topology() == expected.tensor_topology()
    if actual.storage_type() == ttnn.StorageType.DEVICE and actual.buffer_address() is not None:
        if x.storage_type() == ttnn.StorageType.DEVICE and actual.spec.compute_packed_buffer_size_bytes() > 0:
            assert actual.buffer_address() != x.buffer_address(), "result aliases the input"
    ttnn.deallocate(expected)
    return actual


# ---------------------------------------------------------------------------
# (a) call forms of ttnn's own unit tests (ttnn_unit_test_refusals.md first)
# ---------------------------------------------------------------------------

TEST_CREATION_SHAPES = [[2, 1, 4, 4], [2, 1280, 8, 8], [2, 640, 16, 16], [2, 1280, 16, 16]]


@pytest.mark.parametrize("shape", TEST_CREATION_SHAPES)
def test_refusal_form_layout_keyword(device, shape):
    """The refused form: ttnn.empty_like(x, layout=ttnn.TILE_LAYOUT), DRAM interleaved bf16 TILE."""
    x = ttnn.to_device(ttnn.from_torch(torch.ones(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT), device)
    _same_call(x, layout=ttnn.TILE_LAYOUT)
    _same_call(x)


def test_mesh_mapper_topologies(device):
    """test_empty_like_preserves_topology_{replicate,shard} on this mesh: topology carried over."""
    shape = [2, 1, 4, 4]
    x = ttnn.from_torch(
        torch.ones(shape, dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )
    _same_call(x, layout=ttnn.TILE_LAYOUT)
    n = device.get_num_devices()
    x = ttnn.from_torch(
        torch.ones([n, 1, 32, 32], dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
    )
    _same_call(x, layout=ttnn.TILE_LAYOUT)
    _same_call(x)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_binary_backward_preallocate_form(device, dtype):
    """test_binary_backward_device_op.py: ttnn.empty_like(a_tt) on (1,1,32,32) / (1,1,32,128) DRAM."""
    for shape in [(1, 1, 32, 32), (1, 1, 32, 128)]:
        x = _make(device, shape, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _same_call(x)
        _same_call(tensor=x)


# ---------------------------------------------------------------------------
# (b) systematic grid of the documented surface
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", ALL_DTYPES, ids=lambda d: str(d).split(".")[-1].lower())
def test_dtype_layout_grid(device, dtype, layout):
    """Every documented dtype x layout as the INPUT, and as an override from a bf16 input."""
    if not (dtype in BLOCK_FLOATS and layout == ttnn.ROW_MAJOR_LAYOUT):
        x = _make(device, (2, 3, 40, 70), dtype, layout)
        _same_call(x)
    base = _make(device, (2, 3, 40, 70), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    # Includes the pairs the native op refuses (block floats with ROW_MAJOR): same error class.
    _same_call(base, dtype=dtype, layout=layout)
    _same_call(base, dtype=dtype)


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize(
    "shape",
    [(), (5,), (3, 7), (3, 33, 65), (2, 1, 4, 4), (1, 2, 3, 4, 5), (2, 1, 2, 1, 2, 31), (1, 1, 1, 1, 1, 1, 2, 64)],
    ids=lambda s: f"rank{len(s)}",
)
def test_rank_grid(device, shape, layout):
    """Rank 4 is answered like the native op. Every other rank is refused with
    ValueError: the golden suite's test_rank3_raises (read-only) pins the rank-4
    input contract, which overrides parity with ttnn.empty_like here."""
    x = _make(device, shape, ttnn.bfloat16, layout)
    if len(shape) == 4:
        _same_call(x)
        _same_call(x, dtype=ttnn.float32)
        return
    for kwargs in ({}, {"dtype": ttnn.float32}):
        with _EXPECT["fn"](ValueError, "rank"):
            gen_empty_like(x, **kwargs)


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("shape", [(0, 4), (2, 0, 4), (1, 1, 0, 32), (0,)], ids=str)
def test_zero_volume(device, shape, layout):
    x = _make(device, shape, ttnn.bfloat16, layout)
    if len(shape) != 4:  # rank contract, see test_rank_grid
        with _EXPECT["fn"](ValueError, "rank"):
            gen_empty_like(x)
        return
    _same_call(x)


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("memory", list(MEMORY_CONFIGS), ids=list(MEMORY_CONFIGS))
def test_memory_config_grid(device, memory, layout):
    """Every buffer type x memory layout as the input placement, with overrides on top."""
    x = _make(device, SHARD_SHAPE, ttnn.bfloat16, layout, memory_config=MEMORY_CONFIGS[memory]())
    _same_call(x)
    _same_call(x, dtype=ttnn.float32)
    _same_call(x, layout=ttnn.ROW_MAJOR_LAYOUT if layout == ttnn.TILE_LAYOUT else ttnn.TILE_LAYOUT)
    for target in MEMORY_CONFIGS.values():
        _same_call(x, memory_config=target())
    _same_call(x, device=device)
    _same_call(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)


def test_unfit_shard_spec_override_raises_like_native(device):
    """A sharded memory_config that does not fit the input's shape: native raises RuntimeError."""
    x = _make(device, (2, 1, 4, 4))
    _same_call(x, memory_config=MEMORY_CONFIGS["l1_width_sharded"]())


def test_tile_shape_not_carried(device):
    """A non-default tile on the input: native returns the default 32x32 tile and its padding."""
    x = ttnn.from_torch(
        torch.ones(1, 1, 16, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((16, 32))
    )
    _same_call(x)
    _same_call(x, dtype=ttnn.float32)


def test_host_input_with_device(device):
    h = _make(None, (2, 1, 4, 4))
    _same_call(h, device=device)
    _same_call(h, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    _same_call(h, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32)


def test_host_input_without_device_returns_host():
    """No device= on a host input: a host tensor of the rebuilt spec (Refinement 3).
    The native op crashes the process here in this build, so it is not run;
    test_gen_empty_like_host_tensor.py covers the form in full."""
    h = _make(None, (2, 1, 4, 4))
    y = gen_empty_like(h)
    assert y.storage_type() == ttnn.StorageType.HOST
    assert y.spec == h.spec


def test_call_style_errors(device):
    """Argument forms the native op rejects with TypeError are rejected the same way."""
    x = _make(device)
    bad_calls = [
        lambda f: f(x, ttnn.float32),  # dtype is keyword-only
        lambda f: f(input_tensor=x),  # the parameter is named ``tensor``
        lambda f: f(x, out=x),
        lambda f: f(x, output_tensor=x),
        lambda f: f(x, optional_tensor=x),
        lambda f: f(),
        lambda f: f(None),
        lambda f: f(torch.ones(2, 2)),
        lambda f: f(x, layout=5),
        lambda f: f(x, memory_config=5),
        lambda f: f(x, device=5),
    ]
    for call in bad_calls:
        with _EXPECT["fn"](TypeError, ""):
            call(ttnn.empty_like)
        with _EXPECT["fn"](TypeError, ""):
            call(gen_empty_like)
    # All-None keywords are the defaults.
    _same_call(x, dtype=None, layout=None, device=None, memory_config=None)


def test_fresh_buffers_and_fast_path(device):
    """Repeated calls on one input (the last-spec fast path) and interleaved inputs stay exact."""
    a = _make(device, (1, 1, 32, 64))
    b = _make(device, (1, 1, 32, 64), ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
    outs = []
    for _ in range(3):
        outs.append(_same_call(a))
        outs.append(_same_call(b))
        outs.append(_same_call(a, dtype=ttnn.bfloat8_b))
    addresses = [o.buffer_address() for o in outs] + [a.buffer_address(), b.buffer_address()]
    assert len(set(addresses)) == len(addresses)


def test_no_device_program(device):
    """Like the native op, every form is a pure allocation: no program is compiled or cached."""
    xs = [
        _make(device, (2, 1, 4, 4)),
        _make(device, SHARD_SHAPE, memory_config=MEMORY_CONFIGS["l1_block_sharded"]()),
        _make(device, (1, 1, 3, 5), layout=ttnn.ROW_MAJOR_LAYOUT),
    ]
    before = device.num_program_cache_entries()
    for x in xs:
        gen_empty_like(x)
        gen_empty_like(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.empty_like(x)
    assert device.num_program_cache_entries() == before
