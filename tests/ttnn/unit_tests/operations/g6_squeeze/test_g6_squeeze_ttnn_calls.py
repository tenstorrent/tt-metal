# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: g6_squeeze answers every ttnn.squeeze call itself.

Each case builds ONE input and runs both stock ttnn.squeeze (black box, public API) and g6_squeeze
on it with the same call form, then compares: the error kind when stock raises; otherwise logical
shape, padded shape, dtype, layout, storage, memory config, whether the output aliases the input's
buffer (stock's view stays a view; stock's program stays a program), and the values bit for bit.

Cases: every call form of ttnn's own tests/ttnn/unit_tests/base_functionality/test_squeeze.py and of
ttnn_unit_test_refusals.md, plus a grid of the documented forms (dim None / int / list / tuple,
every dtype, both layouts, DRAM and L1 interleaved, sharded views, host tensors, zero volume).
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_squeeze import g6_squeeze

R, T = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
_NODIM = "nodim"

# (shape, dim) call forms of ttnn's test_squeeze.py (test_squeeze, _default, _multiple_dims, _error_cases)
TTNN_TEST_FORMS = [
    ((), 0),
    ((), -1),
    ((1,), 0),
    ((19,), 0),
    ((1, 19), 0),
    ((1, 32, 16), 0),
    ((1, 1, 24576), 0),
    ((1, 1, 1, 30), 2),
    ((1, 1, 1, 256), 2),
    ((1, 1, 1, 30), -1),
    ((1, 1, 1, 256), -1),
    ((1, 1, 480, 640), 1),
    ((3, 50, 1, 1, 768), -2),
    ((3, 197, 1, 1, 768), -2),
    ((3, 50, 1, 1, 1024), -2),
    ((3, 197, 1, 1, 1024), -2),
    ((3, 1370, 1, 1, 1280), -2),
    ((), _NODIM),
    ((1,), _NODIM),
    ((1, 2), _NODIM),
    ((1, 32, 16), _NODIM),
    ((1, 1, 1, 256), _NODIM),
    ((1, 1, 480, 640), _NODIM),
    ((3, 1, 1, 1, 1280), _NODIM),
    ((), []),
    ((), [-1]),
    ((1,), [0]),
    ((1, 2), [0]),
    ((1, 1, 1, 256), []),
    ((1, 1, 1, 256), [0, 1]),
    ((1, 1, 1, 256), [-4, -3]),
    ((1, 1, 480, 640), [0, 1]),
    ((3, 1, 1, 1, 1280), [1, 2, 3]),
    ((1, 1, 1, 256), [4]),
    ((1, 1, 1, 256), [-5]),
    ((1, 1, 1, 256), [0, 0]),
    ((1, 1, 1, 256), [0, -4]),
    ((1, 1, 480, 640), [0]),
    ((3, 1, 1, 1, 1280), [1, 2, 3]),
]

# Forms whose output pages differ from the input's (stock launches a program), plus edge forms.
PROGRAM_FORMS = [
    ((1, 32, 1, 64), 2),
    ((2, 30, 1), 2),
    ((2, 30, 1), -1),
    ((4, 1, 64), 1),
    ((1, 64, 1), 2),
    ((5, 1), 1),
    ((1, 2, 1, 3, 1, 1), _NODIM),
    ((1, 2, 1, 3, 1), None),
    ((33, 1, 100), 1),
    ((2, 70, 1), 2),
    ((3, 1, 40, 1), [1, 3]),
    ((1, 2, 1, 3, 1, 1), [-1, -2]),
    ((64, 1, 1), _NODIM),
    ((7, 45, 1, 1), _NODIM),
    ((1, 1), 1),
    ((1, 3, 1), -1),
]
EDGE_FORMS = [
    ((2, 3), 0),
    ((2, 3), [0, 1]),
    ((1, 1, 1, 1, 1, 1, 1, 32), 0),
    ((0, 1, 32), 1),
    ((1, 0, 32), 0),
    ((2, 0, 1), 2),
    ((1, 1), [0, 1]),
    ((1, 1, 1, 256), [1, 0]),
    ((1, 1, 1, 256), [-1, 0]),
    ((1, 1, 1, 256), (0, 1)),
    ((1, 1, 1, 256), True),
    ((1, 1, 1, 256), 4),
    ((1, 1, 1, 256), -5),
    ((), 1),
    ((), [0, -1]),
    ((), [1]),
    ((1, 1, 2048, 3072), 0),
    ((1, 1, 66, 128, 32), 0),
    ((1, 1, 131072), 1),
    ((1, 32, 2560), 0),
]
# The first call form of each row of ttnn_unit_test_refusals.md.
REFUSAL_FORMS = [
    ((), []),
    ((), _NODIM),
    ((3, 50, 1, 1, 768), -2),
    ((1,), 0),
    ((), 0),
    ((), -1),
    ((1, 19), 0),
    ((1, 1, 1, 30), 2),
    ((1, 1, 1, 30), -1),
    ((1, 1, 1, 256), -1),
]


def _torch_input(shape, dtype):
    if dtype in (ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8):
        return torch.randint(0, 200, shape if shape else (), dtype=torch.int32)
    return torch.randn(shape if shape else ())


def _call(fn, x, dim):
    return fn(x) if dim == _NODIM else fn(x, dim)


def _bits(t):
    t = t.contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def compare(device, shape, dim, layout, dtype=ttnn.bfloat16, mem=DRAM, on_device=True):
    torch.manual_seed(hash((shape, str(dim))) % 1000)
    t = _torch_input(shape, dtype)
    try:
        x = ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=device if on_device else None,
            memory_config=mem if on_device else None,
        )
    except Exception as e:  # the input itself cannot be built (e.g. bfloat8_b ROW_MAJOR): no call form
        pytest.skip(f"input not buildable: {type(e).__name__}")
    stock_exc = op_exc = None
    try:
        ref = _call(ttnn.squeeze, x, dim)
    except Exception as e:
        stock_exc = e
    try:
        got = _call(g6_squeeze, x, dim)
    except Exception as e:
        op_exc = e
    if stock_exc is not None:
        assert op_exc is not None, f"stock raised {type(stock_exc).__name__}, op answered"
        assert isinstance(
            op_exc, type(stock_exc)
        ), f"op raised {type(op_exc).__name__}, stock {type(stock_exc).__name__}"
        return
    assert op_exc is None, f"op refused a call stock answers: {type(op_exc).__name__}: {op_exc}"
    assert tuple(got.shape) == tuple(ref.shape)
    assert tuple(got.padded_shape) == tuple(ref.padded_shape)
    assert got.dtype == ref.dtype and got.layout == ref.layout
    assert got.storage_type() == ref.storage_type()
    if on_device:
        assert got.memory_config() == ref.memory_config(), f"{got.memory_config()} != {ref.memory_config()}"
        stock_view = ref.buffer_address() == x.buffer_address()
        op_view = got.buffer_address() == x.buffer_address()
        assert op_view == stock_view, f"stock view={stock_view}, op view={op_view}"
    a = ttnn.to_torch(got)
    if on_device:
        b = ttnn.to_torch(ref)
    else:
        # Stock's host result of a page-changing TILE squeeze is not readable back (its to_torch
        # raises: the host data is not re-tiled). The op's host result is checked against torch.
        b = _call(torch.squeeze, ttnn.to_torch(x), dim)
    assert a.shape == b.shape
    assert torch.equal(_bits(a), _bits(b)), f"max diff {(a.float() - b.float()).abs().max()}"


@pytest.mark.parametrize("layout", [R, T], ids=["rm", "tile"])
@pytest.mark.parametrize("shape,dim", TTNN_TEST_FORMS + REFUSAL_FORMS, ids=str)
def test_ttnn_unit_test_forms(device, shape, dim, layout):
    compare(device, shape, dim, layout)


@pytest.mark.parametrize("layout", [R, T], ids=["rm", "tile"])
@pytest.mark.parametrize("shape,dim", PROGRAM_FORMS + EDGE_FORMS, ids=str)
def test_program_and_edge_forms(device, shape, dim, layout):
    compare(device, shape, dim, layout)


_DTYPES = [ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8]
_DTYPE_FORMS = [((1, 2, 32, 64), 0), ((2, 64, 1), 2), ((40, 1, 96), 1), ((1, 3, 1, 1), _NODIM)]


@pytest.mark.parametrize("layout", [R, T], ids=["rm", "tile"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("shape,dim", _DTYPE_FORMS, ids=str)
def test_dtypes(device, shape, dim, dtype, layout):
    compare(device, shape, dim, layout, dtype=dtype)


@pytest.mark.parametrize("layout", [R, T], ids=["rm", "tile"])
@pytest.mark.parametrize(
    "shape,dim", [((1, 2, 32, 64), 0), ((2, 64, 1), 2), ((40, 1, 96), 1), ((1, 1, 1, 30), 2)], ids=str
)
def test_l1_interleaved(device, shape, dim, layout):
    compare(device, shape, dim, layout, mem=L1)


@pytest.mark.parametrize("layout", [R, T], ids=["rm", "tile"])
@pytest.mark.parametrize("shape,dim", [((1, 2, 32, 64), 0), ((2, 64, 1), 2), ((40, 1, 96), 1), ((), _NODIM)], ids=str)
def test_host_tensor(device, shape, dim, layout):
    compare(device, shape, dim, layout, on_device=False)


def _sharded(strategy, shard_shape, cores_x=2, cores_y=1):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores_x - 1, cores_y - 1))})
    return ttnn.MemoryConfig(
        strategy, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


_HS, _WS, _BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
SHARDED_FORMS = [
    ((1, 2, 32, 64), 0, _HS, [32, 64], 2, 1),
    ((2, 1, 32, 64), 1, _HS, [32, 64], 2, 1),
    ((1, 2, 32, 64), 0, _WS, [64, 32], 2, 1),
    ((1, 2, 32, 64), 0, _BS, [32, 32], 2, 2),
    ((1, 64, 1, 64), 2, _WS, [64, 32], 2, 1),
    ((2, 64, 1), 2, _HS, [64, 32], 2, 1),
    ((2, 64, 1), 2, _WS, [128, 32], 1, 1),
    ((2, 64, 1), 2, _BS, [64, 32], 2, 1),
    ((4, 64, 1), 2, _HS, [64, 32], 4, 1),
    ((4, 64, 1), 2, _HS, [128, 32], 2, 1),
    ((4, 64, 1), 2, _HS, [64, 32], 2, 2),
    ((8, 1, 64), 1, _HS, [32, 64], 8, 1),
    ((8, 1, 64), 1, _WS, [256, 32], 2, 1),
    ((64, 1, 128), 1, _HS, [256, 128], 8, 1),
    ((64, 1, 128), 1, _BS, [256, 64], 2, 8),
    ((4, 64, 1), 2, _HS, [64, 16], 4, 1),
    ((4, 64, 1), 2, _HS, [128, 8], 2, 1),
    ((1, 256, 1), 2, _HS, [64, 8], 4, 1),
    ((1, 256, 1), 2, _HS, [64, 32], 4, 1),
    ((2, 64, 1), 2, _WS, [128, 32], 2, 1),
    ((8, 1, 64), 1, _WS, [256, 32], 3, 1),
    ((8, 1, 96), 1, _WS, [256, 32], 4, 1),
    ((8, 64, 1), 2, _HS, [128, 32], 8, 1),
    ((3, 64, 1), 2, _HS, [32, 8], 6, 1),
    ((1, 64, 1), 2, _HS, [32, 32], 2, 1),
]


@pytest.mark.parametrize("layout", [R, T], ids=["rm", "tile"])
@pytest.mark.parametrize("shape,dim,strategy,shard,cx,cy", SHARDED_FORMS, ids=str)
def test_sharded_views(device, shape, dim, strategy, shard, cx, cy, layout):
    compare(device, shape, dim, layout, mem=_sharded(strategy, shard, cx, cy))


def test_keyword_forms(device, expect_error):
    x = ttnn.from_torch(torch.randn(1, 2, 32, 64), dtype=ttnn.bfloat16, layout=T, device=device)
    for kwargs in ({"dim": 0}, {"input_tensor": x, "dim": 0}, {"dim": None}):
        args = () if "input_tensor" in kwargs else (x,)
        ref, got = ttnn.squeeze(*args, **kwargs), g6_squeeze(*args, **kwargs)
        assert tuple(got.shape) == tuple(ref.shape)
    for bad in (0.0, "0", [0.0]):
        with expect_error(TypeError, ""):
            ttnn.squeeze(x, bad)
        with expect_error(TypeError, ""):
            g6_squeeze(x, bad)
