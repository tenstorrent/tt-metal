# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: g6_triu answers every call ttnn.triu answers, with the same result.

Each case builds one input, runs stock `ttnn.triu` (black box, public API) and `g6_triu` on it with the same
arguments, and compares the whole output contract: values (bit patterns for bfloat16 / float32 / int32 /
uint32, values for the block-float formats), logical and padded shape, dtype, layout, memory config, storage,
and that the result is a new tensor. Where stock raises, g6_triu must raise the same kind of error.

Sources of the call forms:
  * ttnn_unit_test_refusals.md: no test of ttnn's own suite calls ttnn.triu (0 refused calls), so it adds none;
  * the stock signature `ttnn.triu(input_tensor, *, diagonal=0, memory_config=None)`, its docstring (FLOAT32,
    BFLOAT16, BFLOAT8_B x TILE, ROW_MAJOR) and black-box probes of the native op: it also takes bfloat4_b, int32
    and uint32, any rank (1-D upward, TILE), unaligned TILE shapes, zero-volume shapes, DRAM / L1, interleaved /
    height / width / block sharded inputs and output memory configs; ROW_MAJOR needs tile-aligned last two dims
    and returns TILE; `diagonal` is an int32 (bool taken as int) and stock's mask is j >= int32(i + diagonal).

The one deliberate difference: g6_triu also takes `diagonal` positionally (its frozen Phase-0 API, used by the
golden suite); stock takes it by keyword only (TypeError). That form is compared against stock's keyword call.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_triu import g6_triu

T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
H_, W_, B_ = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK
BIT_DTYPES = {ttnn.bfloat16: torch.int16, ttnn.float32: torch.int32, ttnn.int32: torch.int32, ttnn.uint32: torch.int32}


def _sharded(shape, strategy, grid):
    return ttnn.create_sharded_memory_config(
        shape,
        core_grid=ttnn.CoreGrid(y=grid[0], x=grid[1]),
        strategy=strategy,
        use_height_and_width_as_shard_shape=False,
    )


def _host(shape, dtype, special=False):
    torch.manual_seed(1234)
    if dtype in (ttnn.int32,):
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    if dtype in (ttnn.uint32, ttnn.uint16, ttnn.uint8):
        return torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
    x = torch.randn(shape, dtype=torch.float32) * 3
    if special and x.numel():
        flat = x.view(-1)
        pats = [float("nan"), float("-inf"), float("inf"), -0.0, 1e-40]
        for k, v in enumerate(pats):
            flat[k::8] = v
    return x


def _device(x, dtype, layout, device, mc=None):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mc)


def _same_result(ours, stock, what):
    assert isinstance(ours, ttnn.Tensor), what
    assert tuple(ours.shape) == tuple(stock.shape), f"{what}: shape {tuple(ours.shape)} vs {tuple(stock.shape)}"
    assert tuple(ours.padded_shape) == tuple(
        stock.padded_shape
    ), f"{what}: padded shape {tuple(ours.padded_shape)} vs {tuple(stock.padded_shape)}"
    assert ours.dtype == stock.dtype, f"{what}: dtype {ours.dtype} vs {stock.dtype}"
    assert ours.layout == stock.layout, f"{what}: layout {ours.layout} vs {stock.layout}"
    assert ours.storage_type() == stock.storage_type(), what
    assert str(ours.memory_config()) == str(
        stock.memory_config()
    ), f"{what}: memory config {ours.memory_config()} vs {stock.memory_config()}"
    a, b = ttnn.to_torch(ours), ttnn.to_torch(stock)
    assert a.shape == b.shape, what
    bits = BIT_DTYPES.get(stock.dtype)
    if bits is not None and a.dtype.itemsize == torch.tensor([], dtype=bits).element_size():
        assert torch.equal(a.view(bits), b.view(bits)), f"{what}: bits differ"
    else:
        assert torch.equal(a, b), f"{what}: values differ"


def _compare(x_dev, device, what, pos_diag=False, **kw):
    """Run stock and ours with the same call; same result or the same kind of error."""
    try:
        stock = ttnn.triu(x_dev, **kw)
        stock_exc = None
    except Exception as e:  # stock's refusal defines the expected error kind
        stock, stock_exc = None, e
    try:
        if pos_diag:
            kw = dict(kw)
            ours = g6_triu(x_dev, kw.pop("diagonal"), **kw)
        else:
            ours = g6_triu(x_dev, **kw)
        ours_exc = None
    except Exception as e:
        ours, ours_exc = None, e
    if stock_exc is not None:
        assert ours_exc is not None, f"{what}: stock raised {type(stock_exc).__name__}, g6_triu answered"
        assert isinstance(
            ours_exc, type(stock_exc)
        ), f"{what}: stock raised {type(stock_exc).__name__}, g6_triu raised {type(ours_exc).__name__}: {ours_exc}"
        return
    assert ours_exc is None, f"{what}: g6_triu refused a call stock answers: {type(ours_exc).__name__}: {ours_exc}"
    _same_result(ours, stock, what)
    if ttnn.is_tensor_storage_on_device(x_dev) and ours.volume():
        assert ours.buffer_address() != x_dev.buffer_address(), f"{what}: result aliases the input"


# --- dtype x layout --------------------------------------------------------------------------------------------
DTYPES = [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.int32, ttnn.uint32]


@pytest.mark.parametrize("layout", [T, R], ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", DTYPES + [ttnn.uint16, ttnn.uint8], ids=str)
@pytest.mark.parametrize("diagonal", [1, -7, 13])
def test_dtype_layout(dtype, layout, diagonal, device):
    if layout == R and dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        pytest.skip("a block-float ROW_MAJOR tensor cannot be built (from_torch refuses it)")
    x_dev = _device(_host((2, 96, 160), dtype), dtype, layout, device)
    _compare(x_dev, device, f"{dtype} {layout} d={diagonal}", diagonal=diagonal)


# --- ranks and shapes ------------------------------------------------------------------------------------------
TILE_SHAPES = [
    (37,),
    (70,),
    (5, 7),
    (37, 50),
    (3, 37, 50),
    (2, 3, 37, 50),
    (2, 1, 3, 40, 70),
    (1, 2, 1, 2, 3, 64, 64),
    (1, 1, 1, 32),
    (1, 1, 32, 1),
    (1, 1, 32, 32),
    (1, 1, 64, 32),
    (1, 1, 32, 96),
    (4, 1, 100, 33),
]


@pytest.mark.parametrize("shape", TILE_SHAPES, ids=str)
@pytest.mark.parametrize("diagonal", [0, 3, -5, 40])
def test_tile_shapes(shape, diagonal, device):
    x_dev = _device(_host(shape, ttnn.bfloat16), ttnn.bfloat16, T, device)
    _compare(x_dev, device, f"tile {shape} d={diagonal}", diagonal=diagonal)


RM_SHAPES = [
    (64, 64),
    (2, 3, 32, 96),
    (1, 2, 1, 2, 3, 64, 64),
    (1, 1, 128, 64),
    (37,),
    (5, 7),
    (37, 50),
    (1, 1, 1, 32),
    (2, 3, 37, 64),
]


@pytest.mark.parametrize("shape", RM_SHAPES, ids=str)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32], ids=str)
@pytest.mark.parametrize("diagonal", [0, 9, -40])
def test_rm_shapes(shape, dtype, diagonal, device):
    x_dev = _device(_host(shape, dtype), dtype, R, device)
    _compare(x_dev, device, f"rm {dtype} {shape} d={diagonal}", diagonal=diagonal)


@pytest.mark.parametrize("layout", [T, R], ids=["tile", "rm"])
@pytest.mark.parametrize("shape", [(0, 32, 32), (2, 0, 32), (32, 0), (1, 1, 0, 0), (0,)], ids=str)
def test_zero_volume(shape, layout, device):
    x_dev = _device(_host(shape, ttnn.bfloat16), ttnn.bfloat16, layout, device)
    _compare(x_dev, device, f"zero volume {shape} {layout}", diagonal=1)


# --- diagonal --------------------------------------------------------------------------------------------------
DIAGONALS = [
    0,
    1,
    -1,
    31,
    32,
    33,
    -32,
    -33,
    95,
    96,
    127,
    128,
    129,
    -95,
    -96,
    -97,
    10**9,
    -(10**9),
    2**31 - 1,
    2**31 - 2,
    2**31 - 40,
    2**31 - 95,
    2**31 - 96,
    2**31 - 97,
    -(2**31),
    -(2**31) + 1,
    True,
    False,
]


@pytest.mark.parametrize("diagonal", DIAGONALS)
@pytest.mark.parametrize("layout", [T, R], ids=["tile", "rm"])
def test_diagonal(diagonal, layout, device):
    x_dev = _device(_host((1, 1, 96, 128), ttnn.bfloat16), ttnn.bfloat16, layout, device)
    _compare(x_dev, device, f"d={diagonal!r} {layout}", diagonal=diagonal)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat8_b, ttnn.int32], ids=str)
@pytest.mark.parametrize("diagonal", [2**31 - 1, 2**31 - 50])
def test_diagonal_wrap_dtypes(dtype, diagonal, device):
    x_dev = _device(_host((2, 96, 64), dtype), dtype, T, device)
    _compare(x_dev, device, f"{dtype} d={diagonal}", diagonal=diagonal)


@pytest.mark.parametrize("diagonal", [1.0, None, "1", 2**31, -(2**31) - 1, 2**40])
def test_diagonal_bad_type(diagonal, device):
    x_dev = _device(_host((64, 64), ttnn.bfloat16), ttnn.bfloat16, T, device)
    _compare(x_dev, device, f"d={diagonal!r}", diagonal=diagonal)


def test_special_values(device):
    """Kept elements are a bit copy (torch.triu, the op's definition and the golden suite's gate). Stock passes
    them through an FPU multiply that canonicalizes: NaN -> +inf (bf16), -0.0 -> +0.0, subnormal -> 0. So
    special patterns are compared with torch.triu, every other position with stock."""
    for dtype, bits in ((ttnn.bfloat16, torch.int16), (ttnn.float32, torch.int32)):
        for layout in (T, R):
            x_dev = _device(_host((1, 1, 96, 64), dtype, special=True), dtype, layout, device)
            xin = ttnn.to_torch(x_dev)
            ours = ttnn.to_torch(g6_triu(x_dev, diagonal=-3))
            stock = ttnn.to_torch(ttnn.triu(x_dev, diagonal=-3))
            assert torch.equal(ours.view(bits), torch.triu(xin, -3).view(bits)), f"{dtype} {layout}: not a bit copy"
            normal = torch.isfinite(xin) & ((xin.float().abs() >= 1.2e-38) | (xin.view(bits) == 0))
            assert torch.equal(
                ours.view(bits)[normal], stock.view(bits)[normal]
            ), f"{dtype} {layout}: differs from stock"


# --- call styles -----------------------------------------------------------------------------------------------
def test_call_styles(device):
    x_dev = _device(_host((1, 1, 64, 96), ttnn.bfloat16), ttnn.bfloat16, T, device)
    ref = ttnn.to_torch(ttnn.triu(x_dev))
    assert torch.equal(ttnn.to_torch(g6_triu(x_dev)), ref), "default diagonal"
    assert torch.equal(ttnn.to_torch(g6_triu(input_tensor=x_dev)), ref), "input_tensor by keyword"
    _compare(x_dev, device, "keyword diagonal", diagonal=5)
    _compare(x_dev, device, "memory_config=None", diagonal=5, memory_config=None)
    _compare(x_dev, device, "positional diagonal (g6_triu only)", pos_diag=True, diagonal=5)
    _compare(x_dev, device, "memory_config of a wrong type", diagonal=1, memory_config="L1")


def test_bad_inputs(device):
    x = _host((64, 64), ttnn.bfloat16)
    for name, arg in [
        ("host tile", ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=T)),
        ("host rm", ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=R)),
    ]:
        _compare(arg, device, name, diagonal=1)
    _compare(x, device, "torch tensor input", diagonal=1)  # stock: TypeError


# --- memory configs --------------------------------------------------------------------------------------------
S = (1, 1, 256, 256)
MEMS = {
    "dram": ttnn.DRAM_MEMORY_CONFIG,
    "l1": ttnn.L1_MEMORY_CONFIG,
    "hs": _sharded(S, H_, (2, 4)),
    "ws": _sharded(S, W_, (2, 4)),
    "bs": _sharded(S, B_, (2, 4)),
}
OUT_MEMS = dict(MEMS, absent="absent")


@pytest.mark.parametrize("out_mem", list(OUT_MEMS))
@pytest.mark.parametrize("in_mem", list(MEMS))
@pytest.mark.parametrize("layout", [T, R], ids=["tile", "rm"])
def test_memory_configs(layout, in_mem, out_mem, device):
    x_dev = _device(_host(S, ttnn.bfloat16), ttnn.bfloat16, layout, device, MEMS[in_mem])
    kw = {"diagonal": 7}
    if out_mem != "absent":
        kw["memory_config"] = OUT_MEMS[out_mem]
    _compare(x_dev, device, f"{layout} {in_mem} -> {out_mem}", **kw)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat8_b, ttnn.int32], ids=str)
@pytest.mark.parametrize("in_mem", ["l1", "hs", "bs"])
def test_memory_configs_dtypes(dtype, in_mem, device):
    x_dev = _device(_host(S, dtype), dtype, T, device, MEMS[in_mem])
    _compare(x_dev, device, f"{dtype} {in_mem}", diagonal=-9)


def test_memory_configs_rm_dtypes(device):
    for dtype in (ttnn.float32, ttnn.int32):
        for in_mem in ("l1", "hs", "ws"):
            x_dev = _device(_host(S, dtype), dtype, R, device, MEMS[in_mem])
            _compare(x_dev, device, f"rm {dtype} {in_mem}", diagonal=-9)


# --- ROW_MAJOR tilize knob (host RM_TILIZE): the parked modes stay correct ---------------------------------------
@pytest.mark.parametrize("mode", ["compute", "direct", "staged"])
@pytest.mark.parametrize(
    "dtype,shape,mem",
    [
        (ttnn.bfloat16, (2, 3, 64, 160), "dram"),
        (ttnn.float32, (1, 1, 96, 128), "dram"),
        (ttnn.int32, (1, 1, 64, 96), "dram"),
        (ttnn.bfloat16, S, "ws"),
        (ttnn.bfloat16, S, "l1"),
    ],
    ids=["bf16", "f32", "int32", "bf16-ws", "bf16-l1"],
)
@pytest.mark.parametrize("diagonal", [5, 2**31 - 70])
def test_rm_tilize_knob(mode, dtype, shape, mem, diagonal, device, monkeypatch):
    from ttnn.operations.g6_triu import g6_triu_program_descriptor as pd

    monkeypatch.setattr(pd, "RM_TILIZE", mode)
    x_dev = _device(_host(shape, dtype, special=dtype != ttnn.int32), dtype, R, device, MEMS[mem])
    xin = ttnn.to_torch(x_dev)
    ours = ttnn.to_torch(g6_triu(x_dev, diagonal=diagonal))
    stock = ttnn.to_torch(ttnn.triu(x_dev, diagonal=diagonal))
    bits = BIT_DTYPES[dtype]
    if diagonal < 2**30:
        assert torch.equal(ours.view(bits), torch.triu(xin, diagonal).view(bits)), f"{mode}: not a bit copy"
    finite = torch.isfinite(xin.float()) & ((xin.float().abs() >= 1.2e-38) | (xin.view(bits) == 0))
    assert torch.equal(ours.view(bits)[finite], stock.view(bits)[finite]), f"{mode}: differs from stock"
