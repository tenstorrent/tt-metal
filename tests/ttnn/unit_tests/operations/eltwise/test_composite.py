# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.nightly.unit_tests.operations.eltwise.backward.utility_funcs import (
    compare_pcc,
    data_gen_with_range,
)
from tests.ttnn.utils_for_testing import assert_with_ulp

pytestmark = pytest.mark.use_module_device


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "min_val, max_val",
    [
        (None, None),
        (-10, None),
        (None, 10),
        (-10, 10),
        (1, -1),
        (0, 0),
        (-1.0, None),
        (None, 1.0),
        (None, None),
        (-0.5, None),
        (None, -0.5),
        (1.0, 0.0),
        (0.0, 1.0),
        ("tensor", None),
        (None, "tensor"),
        ("tensor", "tensor"),
    ],
)
def test_unary_composite_clamp_ttnn(input_shapes, min_val, max_val, device, expect_error):
    in_data1, input_tensor1 = data_gen_with_range(input_shapes, -100, 100, device)

    if min_val == "tensor":
        min, min_tensor = data_gen_with_range(input_shapes, -10, 10, device)
    elif min_val is None:
        min, min_tensor = None, None
    else:
        min, min_tensor = min_val, min_val

    if max_val == "tensor":
        max, max_tensor = data_gen_with_range(input_shapes, -10, 10, device)
    elif max_val is None:
        max, max_tensor = None, None
    else:
        max, max_tensor = max_val, max_val

    if min is None and max is None:
        with expect_error(RuntimeError, "Only one of 'min' or 'max' can be None. Please provide one value"):
            ttnn.clamp(input_tensor1, min_tensor, max_tensor)
    else:
        output_tensor = ttnn.clamp(input_tensor1, min_tensor, max_tensor)
        golden_function = ttnn.get_golden_function(ttnn.clamp)
        golden_tensor = golden_function(in_data1, min, max)
        comp_pass = compare_pcc([output_tensor], [golden_tensor])
        assert comp_pass


@pytest.mark.parametrize(
    "min_val, max_val",
    [
        (-10, None),
        (None, 10),
        (-10, 10),
    ],
)
def test_clamp_tensor_bounds_output_tensor(min_val, max_val, device):
    # Regression test for issue #55334: the tensor-bounds overload of ttnn.clamp
    # ignored the output_tensor argument and silently left the caller-supplied
    # buffer unwritten.
    input_shape = torch.Size([1, 1, 32, 32])
    in_data, input_tensor = data_gen_with_range(input_shape, -100, 100, device)

    min_tensor = (
        ttnn.full(input_shape, min_val, device=device, layout=ttnn.TILE_LAYOUT) if min_val is not None else None
    )
    max_tensor = (
        ttnn.full(input_shape, max_val, device=device, layout=ttnn.TILE_LAYOUT) if max_val is not None else None
    )

    preallocated_output = ttnn.zeros(input_shape, device=device, layout=ttnn.TILE_LAYOUT)
    result = ttnn.clamp(input_tensor, min_tensor, max_tensor, output_tensor=preallocated_output)

    golden_function = ttnn.get_golden_function(ttnn.clamp)
    golden_tensor = golden_function(in_data, min_val, max_val)

    # The op's return value must match the golden result...
    assert compare_pcc([result], [golden_tensor])
    # ...and the preallocated output_tensor buffer must have actually been written.
    assert compare_pcc([preallocated_output], [golden_tensor])


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "min_val, max_val",
    [
        (None, None),
        (-10, None),
        (None, 10),
        (-10, 10),
        (1, -1),
        (0, 0),
        (-1.0, None),
        (None, 1.0),
        (None, None),
        (-0.5, None),
        (None, -0.5),
        (1.0, 0.0),
        (0.0, 1.0),
        ("tensor", None),
        (None, "tensor"),
        ("tensor", "tensor"),
    ],
)
def test_unary_composite_clip_ttnn(input_shapes, min_val, max_val, device, expect_error):
    in_data1, input_tensor1 = data_gen_with_range(input_shapes, -100, 100, device)

    if min_val == "tensor":
        min, min_tensor = data_gen_with_range(input_shapes, -10, 10, device)
    elif min_val is None:
        min, min_tensor = None, None
    else:
        min, min_tensor = min_val, min_val

    if max_val == "tensor":
        max, max_tensor = data_gen_with_range(input_shapes, -10, 10, device)
    elif max_val is None:
        max, max_tensor = None, None
    else:
        max, max_tensor = max_val, max_val

    if min is None and max is None:
        with expect_error(RuntimeError, "Only one of 'min' or 'max' can be None. Please provide one value"):
            ttnn.clip(input_tensor1, min_tensor, max_tensor)
    else:
        output_tensor = ttnn.clip(input_tensor1, min_tensor, max_tensor)
        golden_function = ttnn.get_golden_function(ttnn.clip)
        golden_tensor = golden_function(in_data1, min, max)
        comp_pass = compare_pcc([output_tensor], [golden_tensor])
        assert comp_pass


@pytest.mark.parametrize("ttnn_op", [ttnn.clip, ttnn.clamp], ids=["clip", "clamp"])
def test_unary_composite_clip_int_scalar_bounds(device, ttnn_op):
    torch.manual_seed(0)
    lo = 2**24 + 1  # 16777217, not representable in float32
    hi = 2**31 - 2  # 2147483646
    in_data = torch.tensor([0, 1, 16777216, 16777217, 16777218, 2147483646, 2147483647, -5], dtype=torch.int32)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_op(input_tensor, lo, hi)
    golden = torch.clip(in_data.to(torch.int64), lo, hi)
    assert torch.equal(ttnn.to_torch(output_tensor).to(torch.int64), golden)


@pytest.mark.parametrize("lo, hi", [(16777217, None), (None, -16777217), (-16777219, 16777219)])
@pytest.mark.parametrize("ttnn_op", [ttnn.clip, ttnn.clamp], ids=["clip", "clamp"])
def test_unary_composite_clip_int_one_sided_bounds(device, ttnn_op, lo, hi):
    in_data = torch.tensor(
        [-2147483647, -16777219, -16777218, -16777217, -5, 0, 16777216, 16777217, 16777219, 2147483647],
        dtype=torch.int32,
    )
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_op(input_tensor, lo, hi)
    golden = torch.clip(in_data.to(torch.int64), lo, hi)
    assert torch.equal(ttnn.to_torch(output_tensor).to(torch.int64), golden)


@pytest.mark.parametrize("lo, hi", [(-10, 1.0), (0, 6.0), (-1.5, 2)])
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("ttnn_op", [ttnn.clip, ttnn.clamp], ids=["clip", "clamp"])
def test_unary_composite_clip_mixed_int_float_bounds(device, ttnn_op, lo, hi, dtype):
    torch.manual_seed(0)
    in_data = torch.randn((1, 1, 32, 32), dtype=torch.float32) * 20
    input_tensor = ttnn.from_torch(in_data, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_op(input_tensor, lo, hi)
    golden = torch.clip(ttnn.to_torch(input_tensor).float(), float(lo), float(hi))
    assert torch.equal(ttnn.to_torch(output_tensor).float(), golden)


@pytest.mark.parametrize("lo, hi", [(0, None), (None, 10)])
@pytest.mark.parametrize("ttnn_op", [ttnn.clip, ttnn.clamp], ids=["clip", "clamp"])
def test_unary_composite_clip_float_tensor_one_sided_int_bound(device, ttnn_op, lo, hi):
    in_data = torch.tensor([[-3.0e7, -12.0, 0.5, 9.0, 3.0e7] + [0.0] * 27] * 32, dtype=torch.float32)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn_op(input_tensor, lo, hi)
    golden = torch.clip(in_data, lo, hi)
    assert torch.equal(ttnn.to_torch(output_tensor), golden)


def test_unary_composite_clip_float_control(device):
    torch.manual_seed(0)
    in_data = torch.randn((1, 1, 4, 4), dtype=torch.float32)
    input_tensor = ttnn.from_torch(in_data, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.clip(input_tensor, -0.5, 0.5)
    golden = torch.clip(in_data, -0.5, 0.5)
    assert torch.equal(ttnn.to_torch(output_tensor), golden)


@pytest.mark.parametrize(
    "input_shapes",
    (torch.Size([1, 1, 89600, 32]),),
)
def test_unary_composite_mish_sharded_ttnn(input_shapes, device):
    in_data = torch.Tensor(size=input_shapes).uniform_(-20, 100).to(torch.bfloat16)
    shard_grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(7, 6),
            ),
        }
    )
    n_cores = 56
    N, C, H, W = in_data.shape
    shard_spec = ttnn.ShardSpec(shard_grid, [N * C * H // n_cores, W], ttnn.ShardOrientation.ROW_MAJOR)
    input_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.from_torch(
        in_data,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=input_mem_config,
    )

    output_tensor = ttnn.mish(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn.mish)
    golden_tensor = golden_function(in_data)
    comp_pass = compare_pcc([output_tensor], [golden_tensor])
    assert comp_pass


# Locks in accuracy at the lower domain boundary (x ~ 0.5), where the exact-summation
# cutoff (NUM_TERMS) places the Euler-Maclaurin tail closest to its asymptotic limit.
@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
    ),
)
@pytest.mark.parametrize("k", [1, 2, 5, 10])
def test_unary_polygamma_boundary_ttnn(input_shapes, k, device):
    torch.manual_seed(213919)
    # Sample the boundary region x in [0.5, 1.0].
    torch_input = torch.rand(input_shapes, dtype=torch.bfloat16) * 0.5 + 0.5
    golden_function = ttnn.get_golden_function(ttnn.polygamma)
    golden_tensor = golden_function(torch_input, k)

    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.polygamma(input_tensor, k)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_ulp(expected_result=golden_tensor, actual_result=output_tensor, ulp_threshold=2)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
        (torch.Size([1, 3, 320, 384])),
    ),
)
@pytest.mark.parametrize(
    "min_val, max_val",
    [
        (None, None),
        (-10, None),
        (None, 10),
        (-10, 10),
        (1, -1),
        (0, 0),
        (-1, None),
        (None, 1),
        (None, None),
        (0, None),
        (None, 0),
        (1, 0),
        (0, 1),
    ],
)
def test_unary_composite_clamp_int_ttnn(input_shapes, min_val, max_val, device, expect_error):
    in_data1 = torch.randint(-100, 100, input_shapes, dtype=torch.int32)
    input_tensor1 = ttnn.from_torch(in_data1, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    if min_val is None:
        min, min_tensor = None, None
    else:
        min, min_tensor = min_val, min_val

    if max_val is None:
        max, max_tensor = None, None
    else:
        max, max_tensor = max_val, max_val

    if min is None and max is None:
        with expect_error(RuntimeError, "Only one of 'min' or 'max' can be None. Please provide one value"):
            ttnn.clamp(input_tensor1, min_tensor, max_tensor)
    else:
        output_tensor = ttnn.clamp(input_tensor1, min_tensor, max_tensor)
        golden_function = ttnn.get_golden_function(ttnn.clamp)
        golden_tensor = golden_function(in_data1, min, max)
        comp_pass = compare_pcc([output_tensor], [golden_tensor])
        assert comp_pass
