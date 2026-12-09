# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3: gen_empty_like on a HOST tensor input.

ttnn's tests/ttnn/unit_tests/operations/data_movement/test_creation.py::test_empty_like_host_tensor
(run with no device open, so no ttnn default device) calls ttnn.empty_like on a host tensor and
expects a host tensor of the input's shape, dtype and layout. That test is replayed here
verbatim against gen_empty_like, plus every dtype x layout and the dtype / layout /
memory_config overrides. Stock cannot be run as the reference on this form: in this build the
native op crashes the process on a host input with no device=. The reference is therefore
the spec stock rebuilds for a device input (logical shape, dtype|override, layout|override,
memory_config|override, default tile), which ttnn.empty_like's documented contract applies
unchanged to a host result.

With ``device=`` a host input allocates on that device; that form IS compared against stock.
The no-device form runs with ttnn's default device cleared, as in ttnn's test.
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
LAYOUTS = [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]
BLOCK_FLOATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)


@pytest.fixture
def no_default_device():
    """The context of ttnn's test_empty_like_host_tensor: no default device.

    This directory's conftest shares one module device, which sets ttnn's default device
    while any test of the module holds it; clear it for the test, restore it afterwards."""
    saved = ttnn.GetDefaultDevice()
    ttnn.SetDefaultDevice(None)
    try:
        yield
    finally:
        ttnn.SetDefaultDevice(saved)


def _host(shape, dtype, layout):
    torch_dtype = (
        torch.int32 if dtype in (ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int8, ttnn.int32) else torch.float32
    )
    return ttnn.from_torch(torch.ones(shape, dtype=torch_dtype), dtype=dtype, layout=layout)


def _expected_spec(x, dtype=None, layout=None, memory_config=None):
    return ttnn.TensorSpec(
        x.shape,
        x.dtype if dtype is None else dtype,
        x.layout if layout is None else layout,
        memory_config=x.memory_config() if memory_config is None else memory_config,
    )


def _check_host(y, spec):
    assert ttnn.is_tensor_storage_on_device(y) is False
    assert y.storage_type() == ttnn.StorageType.HOST
    assert y.device() is None
    assert y.spec == spec
    assert tuple(y.shape) == tuple(spec.shape)
    padded = list(spec.shape)
    if spec.layout == ttnn.TILE_LAYOUT:  # default 32x32 tile, padded from the logical shape
        padded[-2:] = [-(-d // 32) * 32 for d in padded[-2:]]
    assert list(y.padded_shape) == padded
    assert y.dtype == spec.dtype and y.layout == spec.layout
    assert y.memory_config() == spec.memory_config


def test_empty_like_host_tensor_replay(no_default_device):
    """Verbatim body of ttnn's test_empty_like_host_tensor."""
    input_tensor = ttnn.from_torch(torch.ones((1, 1, 32, 32), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
    output_tensor = gen_empty_like(input_tensor)

    assert ttnn.is_tensor_storage_on_device(output_tensor) is False
    assert list(output_tensor.shape) == list(input_tensor.shape)
    assert output_tensor.dtype == input_tensor.dtype
    assert output_tensor.layout == input_tensor.layout


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", ALL_DTYPES, ids=lambda d: str(d).split(".")[-1].lower())
def test_host_dtype_layout_grid(no_default_device, dtype, layout):
    if dtype in BLOCK_FLOATS and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("block floats exist only in TILE layout (from_torch refuses the input)")
    x = _host((2, 3, 33, 65), dtype, layout)
    y = gen_empty_like(x)
    _check_host(y, _expected_spec(x))
    assert y.tensor_topology() == x.tensor_topology()


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", ALL_DTYPES, ids=lambda d: str(d).split(".")[-1].lower())
def test_host_overrides(no_default_device, dtype, layout, expect_error):
    x = _host((1, 2, 40, 70), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    if dtype in BLOCK_FLOATS and layout == ttnn.ROW_MAJOR_LAYOUT:
        # Same refusal as a device input (TensorSpec construction).
        with expect_error(RuntimeError, ""):
            gen_empty_like(x, dtype=dtype, layout=layout)
        return
    _check_host(gen_empty_like(x, dtype=dtype, layout=layout), _expected_spec(x, dtype, layout))
    _check_host(gen_empty_like(x, dtype=dtype), _expected_spec(x, dtype))
    _check_host(gen_empty_like(tensor=x, layout=layout), _expected_spec(x, layout=layout))


def test_host_memory_config_override(no_default_device, expect_error):
    x = _host((1, 1, 64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    _check_host(
        gen_empty_like(x, memory_config=ttnn.L1_MEMORY_CONFIG), _expected_spec(x, memory_config=ttnn.L1_MEMORY_CONFIG)
    )
    with expect_error(TypeError, ""):
        gen_empty_like(x, memory_config=3)


def test_host_results_are_independent(no_default_device):
    """Every call returns a new host buffer, and the input stays untouched."""
    x = ttnn.from_torch(torch.arange(32 * 32, dtype=torch.float32).reshape(1, 1, 32, 32), layout=ttnn.TILE_LAYOUT)
    before = ttnn.to_torch(x)
    a, b = gen_empty_like(x), gen_empty_like(x)
    assert a is not b
    assert torch.equal(ttnn.to_torch(x), before)


def test_host_rank3(no_default_device):
    """Refinement 4: a rank-3 host input gives a host tensor of its spec (was the rank-4 refusal)."""
    x = ttnn.from_torch(torch.ones((1, 32, 32), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
    y = gen_empty_like(x)
    assert y.storage_type() == ttnn.StorageType.HOST and y.spec == x.spec


def test_host_input_with_device_matches_stock(device):
    """device= given: allocate on that device, like stock (compared against ttnn.empty_like)."""
    x = _host((1, 1, 32, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    for kwargs in (
        {},
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        {"dtype": ttnn.float32, "layout": ttnn.ROW_MAJOR_LAYOUT},
    ):
        expected = ttnn.empty_like(x, device=device, **kwargs)
        y = gen_empty_like(x, device=device, **kwargs)
        assert y.storage_type() == expected.storage_type() == ttnn.StorageType.DEVICE
        assert y.spec == expected.spec
        assert tuple(y.padded_shape) == tuple(expected.padded_shape)
        assert y.memory_config() == expected.memory_config()
        ttnn.deallocate(y)
        ttnn.deallocate(expected)
