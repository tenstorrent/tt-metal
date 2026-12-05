# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.add and ttnn.subtract on INT8: the result keeps the input dtype and wraps modulo 256, as in torch."""

import pytest
import torch
import ttnn


def _to_device(torch_tensor, device, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        torch_tensor, dtype=ttnn.int8, device=device, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


ADD_SUB_OPS = [(ttnn.add, torch.add), (ttnn.subtract, torch.sub)]


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        (torch.Size([256, 256]), torch.Size([256, 256])),  # full int8 range
        (torch.Size([1, 1, 32, 32]), torch.Size([1, 1, 32, 32])),
        (torch.Size([5, 32, 32]), torch.Size([32, 32])),
        (torch.Size([1, 2, 32]), torch.Size([1, 2, 32])),
        (torch.Size([1]), torch.Size([1, 5, 12])),
        (torch.Size([1, 2, 32, 64, 125]), torch.Size([1, 2, 32, 1, 1])),
        (torch.Size([]), torch.Size([])),
        (torch.Size([5]), torch.Size([1])),
    ],
)
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_OPS)
def test_binary_add_sub_int8(device, ttnn_op, torch_op, a_shape, b_shape, layout):
    if a_shape == b_shape == torch.Size([256, 256]):
        values = torch.arange(-128, 128, dtype=torch.int32)
        torch_input_tensor_a = values.reshape(256, 1).expand(256, 256).to(torch.int8).contiguous()
        torch_input_tensor_b = values.reshape(1, 256).expand(256, 256).to(torch.int8).contiguous()
    else:
        torch.manual_seed(0)
        torch_input_tensor_a = torch.randint(-128, 128, a_shape, dtype=torch.int32).to(torch.int8)
        torch_input_tensor_b = torch.randint(-128, 128, b_shape, dtype=torch.int32).to(torch.int8)
    torch_output_tensor = torch_op(torch_input_tensor_a, torch_input_tensor_b)
    assert torch_output_tensor.dtype == torch.int8

    output_tensor = ttnn_op(
        _to_device(torch_input_tensor_a, device, layout), _to_device(torch_input_tensor_b, device, layout)
    )
    assert output_tensor.dtype == ttnn.int8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("scalar_pos", ["rhs", "lhs"])
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_OPS)
def test_add_sub_int8_scalar(device, ttnn_op, torch_op, scalar_pos, layout):
    values = torch.arange(-128, 128, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(8, 32).to(torch.int8).contiguous()
    a = _to_device(torch_input_tensor_a, device, layout)
    for scalar in sorted({-128, -127, 0, 1, 5, 126, 127}):
        if scalar_pos == "rhs":
            torch_output_tensor = torch_op(torch_input_tensor_a, torch.tensor(scalar, dtype=torch.int8))
            output_tensor = ttnn_op(a, scalar)
        else:
            torch_output_tensor = torch_op(torch.tensor(scalar, dtype=torch.int8), torch_input_tensor_a)
            output_tensor = ttnn_op(scalar, a)
        assert output_tensor.dtype == ttnn.int8
        assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor), f"scalar={scalar}"


@pytest.mark.parametrize("scalar", [float(256), -129.0, 2.5, float("inf")])
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract])
def test_add_sub_int8_overflow_scalar(device, expect_error, ttnn_op, scalar):
    a = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.int8), device)
    with expect_error(RuntimeError, r"cannot represent the scalar"):
        ttnn_op(a, scalar)


@pytest.mark.parametrize("output_dtype", [ttnn.int32, ttnn.uint16, ttnn.bfloat16])
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract])
def test_add_sub_int8_wider_out_dtype(device, expect_error, ttnn_op, output_dtype):
    a = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.int8), device)
    b = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.int8), device)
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
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_OPS)
def test_add_sub_int8_post_activation(device, ttnn_op, torch_op, ttnn_activation, torch_activation):
    values = torch.arange(-128, 128, dtype=torch.int32)
    torch_input_tensor_a = values.reshape(256, 1).expand(256, 256).to(torch.int8).contiguous()
    torch_input_tensor_b = values.reshape(1, 256).expand(256, 256).to(torch.int8).contiguous()
    torch_output_tensor = torch_activation(torch_op(torch_input_tensor_a, torch_input_tensor_b))

    output_tensor = ttnn_op(
        _to_device(torch_input_tensor_a, device),
        _to_device(torch_input_tensor_b, device),
        activations=[ttnn_activation],
    )
    assert output_tensor.dtype == ttnn.int8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)


@pytest.mark.parametrize("activation_arg", ["input_tensor_a_activations", "input_tensor_b_activations"])
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.subtract])
def test_add_sub_int8_rejects_activations(device, expect_error, ttnn_op, activation_arg):
    a = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.int8), device)
    b = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.int8), device)
    with expect_error(RuntimeError, r"Input activations are not supported for 8-bit add and subtract"):
        ttnn_op(a, b, **{activation_arg: [ttnn.UnaryOpType.RELU]})


@pytest.mark.parametrize("ttnn_op", [ttnn.addalpha, ttnn.subalpha])
def test_addalpha_subalpha_int8_rejected(device, expect_error, ttnn_op):
    a = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.int8), device)
    b = _to_device(torch.zeros((1, 1, 32, 32), dtype=torch.int8), device)
    with expect_error(RuntimeError, r"Input activations are not supported for 8-bit add and subtract"):
        ttnn_op(a, b, 2.0)


@pytest.mark.parametrize("ttnn_op, torch_op", [(ttnn.add_, torch.add), (ttnn.subtract_, torch.sub)])
def test_add_sub_int8_inplace(device, ttnn_op, torch_op):
    torch.manual_seed(1)
    torch_input_tensor_a = torch.randint(-128, 128, (1, 1, 64, 64), dtype=torch.int32).to(torch.int8)
    torch_input_tensor_b = torch.randint(-128, 128, (1, 1, 64, 64), dtype=torch.int32).to(torch.int8)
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
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_OPS)
def test_add_sub_int8_subtile_broadcast(device, ttnn_op, torch_op, layout, a_shape, b_shape):
    torch.manual_seed(3)
    torch_input_tensor_a = torch.randint(-128, 128, a_shape, dtype=torch.int32).to(torch.int8)
    torch_input_tensor_b = torch.randint(-128, 128, b_shape, dtype=torch.int32).to(torch.int8)
    torch_output_tensor = torch_op(torch_input_tensor_a, torch_input_tensor_b)

    a = _to_device(torch_input_tensor_a, device, layout)
    b = _to_device(torch_input_tensor_b, device, layout)
    output_tensor = ttnn_op(a, b)
    assert output_tensor.dtype == ttnn.int8
    assert torch.equal(ttnn.to_torch(output_tensor), torch_output_tensor)


SHARD_CASES = [
    pytest.param((256, 128), (256, 128), ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=2, x=1), id="height"),
    pytest.param((128, 256), (128, 256), ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=1, x=2), id="width"),
    pytest.param((256, 256), (256, 256), ttnn.ShardStrategy.BLOCK, ttnn.CoreGrid(y=2, x=2), id="block"),
]


@pytest.mark.parametrize("a_shape, b_shape, strategy, core_grid", SHARD_CASES)
@pytest.mark.parametrize("ttnn_op, torch_op", ADD_SUB_OPS)
def test_add_sub_int8_sharded(device, ttnn_op, torch_op, a_shape, b_shape, strategy, core_grid):
    torch.manual_seed(4)
    torch_input_tensor_a = torch.randint(-128, 128, a_shape, dtype=torch.int32).to(torch.int8)
    torch_input_tensor_b = torch.randint(-128, 128, b_shape, dtype=torch.int32).to(torch.int8)
    mem_config = ttnn.create_sharded_memory_config(a_shape, core_grid, strategy)
    a = _to_device(torch_input_tensor_a, device)
    b = _to_device(torch_input_tensor_b, device)
    a = ttnn.to_memory_config(a, mem_config)
    b = ttnn.to_memory_config(b, mem_config)

    output_tensor = ttnn_op(a, b)
    assert output_tensor.memory_config().is_sharded()
    assert torch.equal(ttnn.to_torch(output_tensor), torch_op(torch_input_tensor_a, torch_input_tensor_b))

    scalar = -7
    output_tensor = ttnn_op(a, scalar)
    assert torch.equal(
        ttnn.to_torch(output_tensor), torch_op(torch_input_tensor_a, torch.tensor(scalar, dtype=torch.int8))
    )
