# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import torch
import pytest
import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        (torch.Size([1, 2, 32]), torch.Size([1, 2, 32])),
        (torch.Size([1]), torch.Size([1, 5, 12])),
        (torch.Size([1, 2, 32, 64, 125]), torch.Size([1, 2, 32, 1, 1])),
        (torch.Size([]), torch.Size([])),
        (torch.Size([5]), torch.Size([1])),
    ],
)
@pytest.mark.parametrize(
    "ttnn_op",
    [ttnn.ne, ttnn.eq, ttnn.lt, ttnn.gt, ttnn.le, ttnn.ge],
)
def test_binary_relational_uint8(a_shape, b_shape, ttnn_op, device):
    low, high = 0, 255
    num_elements = max(int(torch.prod(torch.tensor(a_shape)).item()), 1)
    torch_input_tensor_a = torch.linspace(high, low, num_elements, dtype=torch.int32)
    corner_cases = torch.tensor([0, 1, 255], dtype=torch.int32)
    torch_input_tensor_a = torch.cat([torch_input_tensor_a, corner_cases])
    torch_input_tensor_a = torch_input_tensor_a[-num_elements:].reshape(a_shape)

    num_elements = max(int(torch.prod(torch.tensor(b_shape)).item()), 1)
    torch_input_tensor_b = torch.linspace(high, low, num_elements, dtype=torch.int32)
    corner_cases = torch.tensor([0, 1, 255], dtype=torch.int32)
    torch_input_tensor_b = torch.cat([torch_input_tensor_b, corner_cases])
    torch_input_tensor_b = torch_input_tensor_b[-num_elements:].reshape(b_shape)

    golden_function = ttnn.get_golden_function(ttnn_op)
    torch_output_tensor = golden_function(torch_input_tensor_a, torch_input_tensor_b, device=device).to(torch.uint8)
    input_tensor_a = ttnn.from_torch(
        torch_input_tensor_a,
        dtype=ttnn.uint8,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    input_tensor_b = ttnn.from_torch(
        torch_input_tensor_b,
        dtype=ttnn.uint8,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn_op(input_tensor_a, input_tensor_b)
    output_tensor = ttnn.to_torch(output_tensor, dtype=torch.uint8)

    assert torch.equal(output_tensor, torch_output_tensor)


@pytest.mark.parametrize("shape", [torch.Size([1, 2, 32]), torch.Size([2, 64, 64])])
@pytest.mark.parametrize("scalar", [0, 1, 128, 255])
@pytest.mark.parametrize(
    "ttnn_op",
    [ttnn.lt, ttnn.gt, ttnn.le, ttnn.ge, ttnn.ne, ttnn.eq],
)
def test_binary_relational_uint8_tensor_scalar(shape, scalar, ttnn_op, device):
    # scalar must be in [0, 255] to stay within the UINT8 value range
    num_elements = int(torch.prod(torch.tensor(shape)).item())
    torch_input = torch.arange(num_elements, dtype=torch.int32).remainder(256).reshape(shape)

    golden_function = ttnn.get_golden_function(ttnn_op)
    torch_output = golden_function(torch_input, scalar, device=device).to(torch.uint8)

    input_tensor = ttnn.from_torch(
        torch_input,
        dtype=ttnn.uint8,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn_op(input_tensor, float(scalar))
    output_tensor = ttnn.to_torch(output_tensor, dtype=torch.uint8)

    assert torch.equal(output_tensor, torch_output)


@pytest.mark.parametrize(
    "ttnn_op, torch_op",
    [
        (ttnn.gt_, torch.gt),
        (ttnn.ge_, torch.ge),
        (ttnn.lt_, torch.lt),
        (ttnn.le_, torch.le),
        (ttnn.eq_, torch.eq),
        (ttnn.ne_, torch.ne),
    ],
)
@pytest.mark.parametrize(
    "lhs_dtype, rhs_dtype",
    [
        pytest.param(ttnn.uint8, ttnn.uint8, id="uint8_tensor"),
        pytest.param(ttnn.uint8, None, id="scalar"),
        pytest.param(ttnn.uint8, ttnn.uint16, id="uint8_uint16"),
        pytest.param(ttnn.uint16, ttnn.uint8, id="uint16_uint8"),
    ],
)
def test_inplace_relational_uint8(ttnn_op, torch_op, lhs_dtype, rhs_dtype, device):
    values = torch.arange(32 * 32, dtype=torch.int32).reshape(1, 1, 32, 32)
    torch_a = values % (512 if lhs_dtype == ttnn.uint16 else 256)
    a = ttnn.from_torch(torch_a, dtype=lhs_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if rhs_dtype is None:
        rhs = 100
        expected = torch_op(torch_a, rhs)
    else:
        torch_b = (values * 7) % (512 if rhs_dtype == ttnn.uint16 else 256)
        rhs = ttnn.from_torch(torch_b, dtype=rhs_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        expected = torch_op(torch_a, torch_b)

    ttnn_op(a, rhs)

    assert a.dtype == lhs_dtype
    assert torch.equal(ttnn.to_torch(a).to(torch.int32), expected.to(torch.int32))


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_inplace_relational_uint8_preserves_lhs_shape_and_layout(device, layout):
    lhs = (torch.arange(32 * 32) % 256).reshape(32, 32).int()
    rhs = (lhs + 1).reshape(1, 1, 32, 32)
    a = ttnn.from_torch(lhs, dtype=ttnn.uint8, layout=layout, device=device)
    b = ttnn.from_torch(rhs, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn.lt_(a, b)

    assert list(a.shape) == [32, 32]
    assert a.layout == layout
    assert torch.equal(ttnn.to_torch(a).int(), (lhs < (rhs.reshape_as(lhs) % 256)).int())


@pytest.mark.parametrize("scalar", [100.5, -1, 65536])
def test_inplace_relational_uint8_rejects_narrowed_scalar(device, scalar, expect_error):
    a = ttnn.from_torch(torch.ones((32, 32)), dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "exactly representable"):
        ttnn.eq_(a, scalar)


def _to_device(torch_tensor, device, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        torch_tensor, dtype=ttnn.uint8, device=device, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


ADD_SUB_MUL_OPS = [(ttnn.add, torch.add), (ttnn.subtract, torch.sub), (ttnn.multiply, torch.mul)]


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        (torch.Size([256, 256]), torch.Size([256, 256])),  # full uint8 range
        (torch.Size([1, 1, 32, 32]), torch.Size([1, 1, 32, 32])),
        (torch.Size([5, 32, 32]), torch.Size([32, 32])),
        (torch.Size([1, 2, 32]), torch.Size([1, 2, 32])),
        (torch.Size([1]), torch.Size([1, 5, 12])),
        (torch.Size([1, 2, 32, 64, 125]), torch.Size([1, 2, 32, 1, 1])),
        (torch.Size([]), torch.Size([])),
        (torch.Size([5]), torch.Size([1])),
    ],
)
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_binary_uint8(device, ttnn_op, torch_op, a_shape, b_shape, layout):
    if a_shape == b_shape == torch.Size([256, 256]):
        values = torch.arange(0, 256, dtype=torch.int32)
        torch_input_tensor_a = values.reshape(256, 1).expand(256, 256).to(torch.uint8).contiguous()
        torch_input_tensor_b = values.reshape(1, 256).expand(256, 256).to(torch.uint8).contiguous()
    else:
        torch.manual_seed(0)
        torch_input_tensor_a = torch.randint(0, 256, a_shape, dtype=torch.int32).to(torch.uint8)
        torch_input_tensor_b = torch.randint(0, 256, b_shape, dtype=torch.int32).to(torch.uint8)
    torch_output_tensor = torch_op(torch_input_tensor_a, torch_input_tensor_b)
    assert torch_output_tensor.dtype == torch.uint8

    output_tensor = ttnn_op(
        _to_device(torch_input_tensor_a, device, layout), _to_device(torch_input_tensor_b, device, layout)
    )
    assert output_tensor.dtype == ttnn.uint8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("scalar_pos", ["rhs", "lhs"])
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_scalar(device, ttnn_op, torch_op, scalar_pos, layout):
    values = torch.arange(0, 256, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(8, 32).to(torch.uint8).contiguous()
    a = _to_device(torch_input_tensor_a, device, layout)
    for scalar in sorted({0, 1, 5, 254, 255}):
        if scalar_pos == "rhs":
            torch_output_tensor = torch_op(torch_input_tensor_a, torch.tensor(scalar, dtype=torch.uint8))
            output_tensor = ttnn_op(a, scalar)
        else:
            torch_output_tensor = torch_op(torch.tensor(scalar, dtype=torch.uint8), torch_input_tensor_a)
            output_tensor = ttnn_op(scalar, a)
        assert output_tensor.dtype == ttnn.uint8
        assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor), f"scalar={scalar}"


@pytest.mark.parametrize("scalar", [float(256), -129.0, 2.5, float("inf")])
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract, ttnn.multiply])
def test_uint8_overflow_scalar(device, expect_error, ttnn_op, scalar):
    a = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.uint8), device)
    with expect_error(RuntimeError, r"cannot represent the scalar"):
        ttnn_op(a, scalar)


@pytest.mark.parametrize("output_dtype", [ttnn.int32, ttnn.uint16, ttnn.bfloat16])
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract, ttnn.multiply])
def test_uint8_wider_out_dtype(device, expect_error, ttnn_op, output_dtype):
    a = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.uint8), device)
    b = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.uint8), device)
    with expect_error(RuntimeError, r"must match the input dtype"):
        ttnn_op(a, b, dtype=output_dtype)


@pytest.mark.parametrize(
    "ttnn_activation, torch_activation",
    [
        pytest.param(ttnn.UnaryOpType.RELU, torch.relu, id="relu"),
        pytest.param(ttnn.UnaryOpType.NEG, torch.neg, id="neg"),
        pytest.param(ttnn.UnaryOpType.SQUARE, torch.square, id="square"),
    ],
)
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_post_activation(device, ttnn_op, torch_op, ttnn_activation, torch_activation):
    values = torch.arange(0, 256, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(256, 1).expand(256, 256).to(torch.uint8).contiguous()
    torch_input_tensor_b = values.reshape(1, 256).expand(256, 256).to(torch.uint8).contiguous()
    torch_output_tensor = torch_activation(torch_op(torch_input_tensor_a, torch_input_tensor_b))

    output_tensor = ttnn_op(
        _to_device(torch_input_tensor_a, device),
        _to_device(torch_input_tensor_b, device),
        activations=[ttnn_activation],
    )
    assert output_tensor.dtype == ttnn.uint8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)


# Torch wraps modulo 256 after every activation.
# A later activation sees the wrapped value of the earlier one.
# NEG then RELU is the case that a single wrap before the chain gets wrong: uint8 RELU(NEG(1)) is 255 and not 0.
POST_ACTIVATION_CHAINS = [
    (ttnn.UnaryOpType.NEG, ttnn.UnaryOpType.RELU),
    (ttnn.UnaryOpType.SQUARE, ttnn.UnaryOpType.RELU),
    (ttnn.UnaryOpType.RELU, ttnn.UnaryOpType.NEG),
    (ttnn.UnaryOpType.NEG, ttnn.UnaryOpType.SQUARE, ttnn.UnaryOpType.RELU),
]
TORCH_ACTIVATIONS = {
    ttnn.UnaryOpType.RELU: torch.relu,
    ttnn.UnaryOpType.NEG: torch.neg,
    ttnn.UnaryOpType.SQUARE: torch.square,
}


@pytest.mark.parametrize("chain", POST_ACTIVATION_CHAINS)
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_post_activation_chain(device, ttnn_op, torch_op, chain):
    values = torch.arange(0, 256, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(256, 1).expand(256, 256).to(torch.uint8).contiguous()
    torch_input_tensor_b = values.reshape(1, 256).expand(256, 256).to(torch.uint8).contiguous()
    torch_output_tensor = torch_op(torch_input_tensor_a, torch_input_tensor_b)
    for activation in chain:
        torch_output_tensor = TORCH_ACTIVATIONS[activation](torch_output_tensor)

    output_tensor = ttnn_op(
        _to_device(torch_input_tensor_a, device),
        _to_device(torch_input_tensor_b, device),
        activations=list(chain),
    )
    assert output_tensor.dtype == ttnn.uint8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)


@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_post_activation_typecast(device, ttnn_op, torch_op):
    # The activation validation accepts a cast back to the input dtype.
    # The lane is already wrapped at that point. The cast must keep the result.
    values = torch.arange(0, 256, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(256, 1).expand(256, 256).to(torch.uint8).contiguous()
    torch_input_tensor_b = values.reshape(1, 256).expand(256, 256).to(torch.uint8).contiguous()
    cast = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, ttnn.DataType.UINT8.value)

    output_tensor = ttnn_op(
        _to_device(torch_input_tensor_a, device),
        _to_device(torch_input_tensor_b, device),
        activations=[cast],
    )
    assert output_tensor.dtype == ttnn.uint8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_op(torch_input_tensor_a, torch_input_tensor_b))


@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_post_activation_float_round_trip(device, ttnn_op, torch_op):
    # While the lane holds float bits it must not get the integer wrap.
    # A round trip through FLOAT32 is the identity on a wrapped lane.
    # The result must therefore be the plain op.
    values = torch.arange(0, 256, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(256, 1).expand(256, 256).to(torch.uint8).contiguous()
    torch_input_tensor_b = values.reshape(1, 256).expand(256, 256).to(torch.uint8).contiguous()
    to_float = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, ttnn.DataType.FLOAT32.value)
    to_int = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.FLOAT32.value, ttnn.DataType.INT32.value)
    a = _to_device(torch_input_tensor_a, device)
    b = _to_device(torch_input_tensor_b, device)
    torch_output_tensor = torch_op(torch_input_tensor_a, torch_input_tensor_b)

    output_tensor = ttnn_op(a, b, activations=[to_float, to_int])
    assert output_tensor.dtype == ttnn.uint8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)

    # The wrap resumes once the lane is an integer again.
    # NEG wraps, the round trip keeps the wrapped value, and RELU sees it.
    output_tensor = ttnn_op(a, b, activations=[ttnn.UnaryOpType.NEG, to_float, to_int, ttnn.UnaryOpType.RELU])
    assert torch.equal(ttnn.to_torch(output_tensor), torch.relu(torch.neg(torch_output_tensor)))


@pytest.mark.parametrize("float_dtype", [ttnn.DataType.FLOAT32, ttnn.DataType.BFLOAT16])
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract, ttnn.multiply])
def test_uint8_rejects_post_activation_ending_in_float(device, expect_error, ttnn_op, float_dtype):
    a = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    b = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    to_float = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, float_dtype.value)
    with expect_error(RuntimeError, r"must end in an integer dtype"):
        ttnn_op(a, b, activations=[to_float])


@pytest.mark.parametrize("activation", [ttnn.UnaryOpType.SQUARE, ttnn.UnaryOpType.NEG])
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract, ttnn.multiply])
def test_uint8_rejects_post_activation_between_float_casts(device, expect_error, ttnn_op, activation):
    a = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    b = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    to_float = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, ttnn.DataType.FLOAT32.value)
    to_int = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.FLOAT32.value, ttnn.DataType.INT32.value)
    with expect_error(RuntimeError, r"cannot run on a .* value of 8-bit add, subtract and multiply"):
        ttnn_op(a, b, activations=[to_float, activation, to_int])


@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_post_activation_integer_casts(device, ttnn_op, torch_op):
    values = torch.arange(0, 256, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(256, 1).expand(256, 256).to(torch.uint8).contiguous()
    torch_input_tensor_b = values.reshape(1, 256).expand(256, 256).to(torch.uint8).contiguous()
    narrow = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, ttnn.DataType.UINT8.value)
    to_bfloat16 = ttnn.UnaryWithParam(
        ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, ttnn.DataType.BFLOAT16.value
    )
    to_int = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.BFLOAT16.value, ttnn.DataType.INT32.value)
    a = _to_device(torch_input_tensor_a, device)
    b = _to_device(torch_input_tensor_b, device)
    torch_output_tensor = torch_op(torch_input_tensor_a, torch_input_tensor_b)

    output_tensor = ttnn_op(a, b, activations=[narrow, ttnn.UnaryOpType.SQUARE])
    assert torch.equal(ttnn.to_torch(output_tensor), torch.square(torch_output_tensor))

    output_tensor = ttnn_op(a, b, activations=[ttnn.UnaryOpType.SQUARE, narrow, ttnn.UnaryOpType.NEG])
    assert torch.equal(ttnn.to_torch(output_tensor), torch.neg(torch.square(torch_output_tensor)))

    output_tensor = ttnn_op(a, b, activations=[to_bfloat16, to_int])
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)


def _cast(source, target):
    return ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, source.value, target.value)


# Each chain comes with what Torch gives for it, from the wrapped result of the op.
CAST_CHAINS = [
    (
        [_cast(ttnn.int32, ttnn.uint8), _cast(ttnn.uint8, ttnn.float32), _cast(ttnn.float32, ttnn.int32)],
        lambda wrapped: wrapped,
    ),
    (
        [_cast(ttnn.int32, ttnn.uint8), _cast(ttnn.uint8, ttnn.bfloat16), _cast(ttnn.bfloat16, ttnn.int32)],
        lambda wrapped: wrapped,
    ),
    ([_cast(ttnn.uint8, ttnn.float32), _cast(ttnn.float32, ttnn.int32)], lambda wrapped: wrapped),
    (
        [_cast(ttnn.uint8, ttnn.bfloat16), _cast(ttnn.bfloat16, ttnn.float32), _cast(ttnn.float32, ttnn.int32)],
        lambda wrapped: wrapped,
    ),
    (
        [
            _cast(ttnn.uint8, ttnn.float32),
            _cast(ttnn.float32, ttnn.int32),
            ttnn.UnaryOpType.NEG,
            ttnn.UnaryOpType.RELU,
        ],
        lambda wrapped: torch.relu(torch.neg(wrapped)),
    ),
    # The wrap resumes after the casts. RELU sees the wrapped SQUARE.
    (
        [
            _cast(ttnn.int32, ttnn.float32),
            _cast(ttnn.float32, ttnn.int32),
            ttnn.UnaryOpType.SQUARE,
            ttnn.UnaryOpType.RELU,
        ],
        lambda wrapped: torch.relu(torch.square(wrapped)),
    ),
]


@pytest.mark.parametrize("chain, torch_chain", CAST_CHAINS)
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_post_activation_cast_chains(device, ttnn_op, torch_op, chain, torch_chain):
    values = torch.arange(0, 256, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(256, 1).expand(256, 256).to(torch.uint8).contiguous()
    torch_input_tensor_b = values.reshape(1, 256).expand(256, 256).to(torch.uint8).contiguous()
    torch_output_tensor = torch_chain(torch_op(torch_input_tensor_a, torch_input_tensor_b))

    output_tensor = ttnn_op(
        _to_device(torch_input_tensor_a, device), _to_device(torch_input_tensor_b, device), activations=chain
    )
    assert output_tensor.dtype == ttnn.uint8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)

    golden_function = ttnn.get_golden_function(ttnn_op)
    golden_tensor = golden_function(torch_input_tensor_a, torch_input_tensor_b, activations=chain)
    assert torch.equal(golden_tensor, torch_output_tensor)


@pytest.mark.parametrize("scalar_first", [False, True])
@pytest.mark.parametrize("chain", POST_ACTIVATION_CHAINS)
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_integral_float_scalar_post_activation_chain(device, ttnn_op, torch_op, chain, scalar_first):
    values = torch.arange(0, 256, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(8, 32).to(torch.uint8).contiguous()
    a = _to_device(torch_input_tensor_a, device)
    golden_function = ttnn.get_golden_function(ttnn_op)
    for scalar in (2.0, 100.0):
        scalar_tensor = torch.tensor(int(scalar), dtype=torch.uint8)
        if scalar_first:
            torch_output_tensor = torch_op(scalar_tensor, torch_input_tensor_a)
        else:
            torch_output_tensor = torch_op(torch_input_tensor_a, scalar_tensor)
        for activation in chain:
            torch_output_tensor = TORCH_ACTIVATIONS[activation](torch_output_tensor)

        operands = (scalar, a) if scalar_first else (a, scalar)
        output_tensor = ttnn_op(*operands, activations=list(chain))
        assert output_tensor.dtype == ttnn.uint8
        assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor), f"scalar={scalar}"

        golden_operands = (scalar, torch_input_tensor_a) if scalar_first else (torch_input_tensor_a, scalar)
        golden_tensor = golden_function(*golden_operands, activations=list(chain))
        assert torch.equal(golden_tensor, torch_output_tensor), f"golden scalar={scalar}"


MISMATCHED_SOURCE_CHAINS = [
    # The lane holds an integer. FLOAT32 to FLOAT32 does nothing and FLOAT32 to INT32 reads the integer as a float.
    [_cast(ttnn.float32, ttnn.float32), _cast(ttnn.float32, ttnn.int32)],
    # The lane holds an integer. UINT16 is neither INT32 nor the input dtype.
    [_cast(ttnn.uint16, ttnn.float32), _cast(ttnn.float32, ttnn.int32)],
    # The lane holds a float. INT32 to INT32 reads the float as an integer.
    [_cast(ttnn.int32, ttnn.float32), _cast(ttnn.int32, ttnn.int32)],
    # The lane holds a float. FP8_E4M3 is a floating-point dtype, but the kernel has no conversion from it.
    [_cast(ttnn.int32, ttnn.float32), _cast(ttnn.fp8_e4m3, ttnn.int32)],
]


@pytest.mark.parametrize("chain", MISMATCHED_SOURCE_CHAINS)
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract, ttnn.multiply])
def test_uint8_rejects_post_activation_cast_from_mismatched_source(device, expect_error, ttnn_op, chain):
    a = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    b = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    with expect_error(RuntimeError, r"Post activation cast from .* is not valid here"):
        ttnn_op(a, b, activations=chain)


@pytest.mark.parametrize(
    "cast_dtype", [ttnn.DataType.UINT16, ttnn.DataType.UINT32, ttnn.DataType.INT8, ttnn.DataType.BFLOAT8_B]
)
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract, ttnn.multiply])
def test_uint8_rejects_post_activation_cast_to_other_dtype(device, expect_error, ttnn_op, cast_dtype):
    a = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    b = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    cast = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, cast_dtype.value)
    with expect_error(RuntimeError, r"Post activation cast to .* is not supported"):
        ttnn_op(a, b, activations=[ttnn.UnaryOpType.NEG, cast, ttnn.UnaryOpType.RELU])


@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract, ttnn.multiply])
def test_uint8_rejects_post_activation_signedness_change_through_float(device, expect_error, ttnn_op):
    # The cast to the other 8-bit dtype and then to float read the wrapped lane in the wrong representation.
    a = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    b = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    activations = [
        ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, ttnn.DataType.INT8.value),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT8.value, ttnn.DataType.FLOAT32.value),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.FLOAT32.value, ttnn.DataType.INT32.value),
    ]
    with expect_error(RuntimeError, r"Post activation cast to .* is not supported"):
        ttnn_op(a, b, activations=activations)


@pytest.mark.parametrize("cast_first", [False, True])
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract, ttnn.multiply])
def test_uint8_rejects_post_activation_without_integer_form(device, expect_error, ttnn_op, cast_first):
    # Activations are validated for an int32 value, including the ones after a cast.
    a = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    b = _to_device(torch.ones((1, 1, 32, 32), dtype=torch.uint8), device)
    to_float = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.INT32.value, ttnn.DataType.FLOAT32.value)
    to_int = ttnn.UnaryWithParam(ttnn.UnaryOpType.TYPECAST, ttnn.DataType.FLOAT32.value, ttnn.DataType.INT32.value)
    activations = (
        [to_float, to_int, ttnn.UnaryOpType.EXP] if cast_first else [ttnn.UnaryOpType.NEG, ttnn.UnaryOpType.EXP]
    )
    with expect_error(RuntimeError, r"does not support integer input dtype"):
        ttnn_op(a, b, activations=activations)


@pytest.mark.parametrize("activation_arg", ["input_tensor_a_activations", "input_tensor_b_activations"])
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract, ttnn.multiply])
def test_uint8_rejects_activations(device, expect_error, ttnn_op, activation_arg):
    a = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.uint8), device)
    b = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.uint8), device)
    with expect_error(RuntimeError, r"Input activations are not supported for 8-bit add, subtract and multiply"):
        ttnn_op(a, b, **{activation_arg: [ttnn.UnaryOpType.RELU]})


@pytest.mark.parametrize("ttnn_op", [ttnn.addalpha, ttnn.subalpha])
def test_binary_addalpha_subalpha_uint8_rejected(device, expect_error, ttnn_op):
    a = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.uint8), device)
    b = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.uint8), device)
    with expect_error(RuntimeError, r"alpha requires floating-point inputs"):
        ttnn_op(a, b, 2.0)


@pytest.mark.parametrize(
    "ttnn_op, torch_op", [(ttnn.add_, torch.add), (ttnn.subtract_, torch.sub), (ttnn.multiply_, torch.mul)]
)
def test_uint8_inplace(device, ttnn_op, torch_op):
    torch.manual_seed(1)
    torch_input_tensor_a = torch.randint(0, 256, (1, 1, 64, 64), dtype=torch.int32).to(torch.uint8)
    torch_input_tensor_b = torch.randint(0, 256, (1, 1, 64, 64), dtype=torch.int32).to(torch.uint8)
    a = _to_device(torch_input_tensor_a, device)
    ttnn_op(a, _to_device(torch_input_tensor_b, device))
    assert torch.equal(ttnn.to_torch(a), torch_op(torch_input_tensor_a, torch_input_tensor_b))


BCAST_SHAPES = [
    pytest.param((1, 2, 64, 96), (1, 2, 1, 96), id="row_b"),
    pytest.param((1, 2, 1, 96), (1, 2, 64, 96), id="row_a"),
    pytest.param((1, 2, 64, 96), (1, 2, 64, 1), id="col_b"),
    pytest.param((1, 2, 64, 1), (1, 2, 64, 96), id="col_a"),
    pytest.param((1, 2, 64, 96), (1, 1, 1, 1), id="scalar_b"),
    pytest.param((1, 1, 1, 1), (1, 2, 64, 96), id="scalar_a"),
    pytest.param((1, 2, 1, 96), (1, 2, 64, 1), id="row_a_col_b"),
    pytest.param((1, 2, 64, 1), (1, 2, 1, 96), id="row_b_col_a"),
    pytest.param((1, 1, 33, 70), (1, 1, 1, 70), id="row_b_unaligned"),
    pytest.param((1, 1, 33, 70), (1, 1, 33, 1), id="col_b_unaligned"),
    pytest.param((3, 1, 33, 70), (1, 1, 1, 1), id="scalar_b_unaligned"),
    pytest.param((5,), (1,), id="rank1_scalar"),
    pytest.param((1, 5, 12), (1,), id="rank1_scalar_b"),
]


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("a_shape, b_shape", BCAST_SHAPES)
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_subtile_broadcast(device, ttnn_op, torch_op, layout, a_shape, b_shape):
    torch.manual_seed(3)
    torch_input_tensor_a = torch.randint(0, 256, a_shape, dtype=torch.int32).to(torch.uint8)
    torch_input_tensor_b = torch.randint(0, 256, b_shape, dtype=torch.int32).to(torch.uint8)
    torch_output_tensor = torch_op(torch_input_tensor_a, torch_input_tensor_b)

    a = _to_device(torch_input_tensor_a, device, layout)
    b = _to_device(torch_input_tensor_b, device, layout)
    output_tensor = ttnn_op(a, b)
    assert output_tensor.dtype == ttnn.uint8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)


SHARD_CASES = [
    pytest.param((256, 128), (256, 128), ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=2, x=1), id="height"),
    pytest.param((128, 256), (128, 256), ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=1, x=2), id="width"),
    pytest.param((256, 256), (256, 256), ttnn.ShardStrategy.BLOCK, ttnn.CoreGrid(y=2, x=2), id="block"),
]


@pytest.mark.parametrize("a_shape, b_shape, strategy, core_grid", SHARD_CASES)
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_MUL_OPS)
def test_uint8_sharded(device, ttnn_op, torch_op, a_shape, b_shape, strategy, core_grid):
    torch.manual_seed(4)
    torch_input_tensor_a = torch.randint(0, 256, a_shape, dtype=torch.int32).to(torch.uint8)
    torch_input_tensor_b = torch.randint(0, 256, b_shape, dtype=torch.int32).to(torch.uint8)
    mem_config = ttnn.create_sharded_memory_config(a_shape, core_grid, strategy)
    a = _to_device(torch_input_tensor_a, device)
    b = _to_device(torch_input_tensor_b, device)
    a = ttnn.to_memory_config(a, mem_config)
    b = ttnn.to_memory_config(b, mem_config)

    output_tensor = ttnn_op(a, b)
    assert output_tensor.memory_config().is_sharded()
    assert torch.equal(ttnn.to_torch(output_tensor), torch_op(torch_input_tensor_a, torch_input_tensor_b))

    scalar = 7
    output_tensor = ttnn_op(a, scalar)
    assert torch.equal(
        ttnn.to_torch(output_tensor), torch_op(torch_input_tensor_a, torch.tensor(scalar, dtype=torch.uint8))
    )
