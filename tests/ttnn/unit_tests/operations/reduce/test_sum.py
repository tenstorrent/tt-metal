# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

pytestmark = pytest.mark.use_module_device

import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_allclose, assert_numeric_metrics, assert_with_ulp, merge_gate_subset
from tt_py_test_utils_common.utility_functions import torch_random

TEST_PADDING_VALUE = -42


@pytest.mark.parametrize(
    *merge_gate_subset(
        {
            "keepdim": [True, False],
            "dim": [-1, -2, (2, 1)],
            "w": [32, 64, 31, 63],
            "h": [32, 64, 41, 37],
            "batch_size": [1, 16],
        },
        keep=lambda batch_size, h, w, **_: batch_size == 16 and h in (64, 41) and w in (64, 31),
    )
)
def test_sum(device, batch_size, h, w, dim, keepdim):
    torch.manual_seed(0)

    torch_input_tensor = torch_random((batch_size, h, w), -100, 100, dtype=torch.bfloat16)
    torch_output_tensor = torch.sum(torch_input_tensor, dim=dim, keepdim=keepdim)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)

    output_tensor = ttnn.sum(input_tensor, dim=dim, keepdim=keepdim)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.TILE_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)

    output_tensor = ttnn.to_torch(output_tensor)
    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=2.471,
        atol=65.280,
        frobenius_threshold=0.007,
    )


@pytest.mark.parametrize("batch_size", [1, 16])
@pytest.mark.parametrize("h", [32, 64, 41, 37])
@pytest.mark.parametrize("w", [32, 64, 31, 63])
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b])
def test_sum_global(device, batch_size, h, w, dtype):
    torch.manual_seed(0)

    torch_input_tensor = torch_random((batch_size, h, w), -100, 100, dtype=torch.bfloat16)
    # Accumulate in FP32 so the scalar golden stays stable across host OpenMP thread counts.
    torch_output_tensor = torch.sum(torch_input_tensor, dtype=torch.float32)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)

    output_tensor = ttnn.sum(input_tensor)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.TILE_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)

    output_tensor = ttnn.to_torch(output_tensor)

    if dtype == ttnn.float32:
        pcc_threshold = 0.999
        rtol = 0.012
        atol = 32.640
        frobenius_threshold = 0.02
    elif dtype == ttnn.bfloat16:
        pcc_threshold = 0.999
        rtol = 0.009
        atol = 65.280
        frobenius_threshold = 0.013
    else:
        pcc_threshold = 0.999
        rtol = 0.062
        atol = 228.480
        frobenius_threshold = 0.068
    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


@pytest.mark.parametrize("n", [1, 9])
@pytest.mark.parametrize("c", [1, 9])
@pytest.mark.parametrize("h", [9, 37])
@pytest.mark.parametrize("w", [9, 63])
@pytest.mark.parametrize("dim", [None, 0, 1, 2, 3])
def test_sum_4d(device, n, c, h, w, dim):
    torch.manual_seed(0)

    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.float32)
    torch_output_tensor = torch.sum(torch_input_tensor, dim=dim)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)

    output_tensor = ttnn.sum(input_tensor, dim=dim)
    output_tensor = ttnn.to_torch(output_tensor)
    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=0.005,
        atol=472.500,
        frobenius_threshold=0.005,
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize(
    "shapes",
    [
        ([2, 1, 512, 2048], [1, 1, 256, 256], 2, 4),
        ([4, 4, 128, 128], [2, 2, 64, 64], 2, 4),
        ([4, 4, 128, 128], [2, 2, 64, 64], 0, 0),
    ],
)
@pytest.mark.parametrize("keepdim", [True])
def test_sum_nd_shard(device, shapes, keepdim):
    torch.manual_seed(0)
    dim = -2
    input_shape, shard_shape, end_x, end_y = shapes
    torch_input_tensor = torch.rand(input_shape)
    torch_output_tensor = torch.sum(torch_input_tensor, dim, keepdim)

    memory_config = ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.L1,
        nd_shard_spec=ttnn.NdShardSpec(
            shard_shape,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(end_x, end_y))}),
        ),
    )
    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.float32, device=device, layout=ttnn.TILE_LAYOUT, memory_config=memory_config
    )
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    op_output_tensor = ttnn.sum(input_tensor, dim=dim, keepdim=keepdim)
    output_tensor = ttnn.to_torch(op_output_tensor)
    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.999,
        rtol=0.001,
        atol=0.194,
        frobenius_threshold=0.001,
    )


@pytest.mark.parametrize(
    "sub_core_grids",
    (
        # single core
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0))]),
        # multiple disjoint cores
        ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            ]
        ),
    ),
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@pytest.mark.parametrize("shape", [(4, 32, 63), (4, 32, 63, 63)])
def test_sum_subcores(device, sub_core_grids, dtype, shape):
    torch.manual_seed(0)

    # Prepare Torch input/output
    torch_input_tensor = torch_random(shape, -100, 100, dtype=torch.bfloat16)
    torch_output_tensor = torch.sum(torch_input_tensor)

    # Prepare TTNN input/output
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor = ttnn.sum(input_tensor, sub_core_grids=sub_core_grids)

    # Compare
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    if dtype == ttnn.bfloat16:
        pcc_threshold = 0.999
        rtol = 1e-06
        atol = 4100
        frobenius_threshold = 0.008
    else:
        pcc_threshold = 0.999
        rtol = 0.015
        atol = 4200
        frobenius_threshold = 0.015
    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


@pytest.mark.parametrize("input_shape", [(32, 32), (16, 2, 32, 3), (16, 2, 32, 24), (1, 1, 64, 64)])
@pytest.mark.parametrize("dim", [None, -1, -2])
@pytest.mark.parametrize("fast_and_approximate_mode", [False, True], ids=["accurate", "fast"])
def test_sum_fp32_fast_and_approximate_mode(device, input_shape, dim, fast_and_approximate_mode):
    """FLOAT32 sum with both values of fast_and_approximate_mode.
    - False (default): accurate SFPU path.
    - True: faster FPU/TF32 path - result is approximate.
    """
    torch.manual_seed(1)

    torch_input_tensor = torch.rand(input_shape, dtype=torch.float32)
    torch_output_tensor = torch.sum(torch_input_tensor, dim=dim)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.float32)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)

    output_tensor = ttnn.sum(input_tensor, fast_and_approximate_mode=fast_and_approximate_mode, dim=dim)
    output_tensor = ttnn.to_torch(ttnn.from_device(output_tensor)).reshape(torch_output_tensor.shape)

    if fast_and_approximate_mode or device.arch() == ttnn.device.Arch.QUASAR:
        assert_allclose(torch_output_tensor, output_tensor, rtol=1e-2, atol=1e-2)
    else:
        assert_with_ulp(expected_result=torch_output_tensor, actual_result=output_tensor, ulp_threshold=2)


@pytest.mark.parametrize("dim", [None, [0, 1, 2, 3]])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_sum_full_tensor_bf16(device, dim, layout):
    torch_input = torch.zeros((1, 2, 32, 64), dtype=torch.bfloat16)
    torch_input[0, 0, :, :32] = 1024.0
    torch_input[0, 0, :, 32:] = -1024.0
    torch_input[0, 1, :, :32] = 1.0
    torch_output = torch.sum(torch_input.double()).to(torch.bfloat16)

    input_tensor = ttnn.from_torch(torch_input, layout=layout, device=device)
    output_tensor = ttnn.sum(input_tensor, dim=dim)

    assert torch.equal(ttnn.to_torch(output_tensor).flatten(), torch_output.flatten())


def test_sum_hw_bf16(device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("Quasar has no SFPU reduce. Tracked in https://github.com/tenstorrent/tt-metal/issues/54145")
    torch_input = torch.full((1, 1, 32, 64), 1024.0, dtype=torch.bfloat16)
    torch_input[0, 0, 16:] = -1024.0
    torch_input[0, 0, 16:, 0] = -1020.0
    torch_output = torch.sum(torch_input.double(), dim=[2, 3], keepdim=True).to(torch.bfloat16)

    input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.sum(input_tensor, dim=[2, 3], keepdim=True)

    assert torch.equal(ttnn.to_torch(output_tensor), torch_output)


@pytest.mark.parametrize(
    "shape, dim, dtype",
    [
        ((8, 16, 64, 64), [0, 1], ttnn.float32),
        ((3, 7, 37, 63), [1], ttnn.float32),
        ((8, 16, 64, 64), [1, 2, 3], ttnn.float32),
        ((8, 16, 64, 64), [0, 1], ttnn.int32),
    ],
)
def test_sum_nc_int32_fp32(device, shape, dim, dtype):
    torch.manual_seed(0)
    if dtype == ttnn.int32:
        torch_input = torch.randint(-1000, 1000, shape, dtype=torch.int32)
    else:
        torch_input = torch.rand(shape, dtype=torch.float32)
    torch_output = torch.sum(torch_input, dim=dim, keepdim=True)

    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.to_torch(ttnn.sum(input_tensor, dim=dim, keepdim=True))

    if dtype == ttnn.int32:
        assert torch.equal(output_tensor, torch_output)
    else:
        assert_with_ulp(expected_result=torch_output, actual_result=output_tensor, ulp_threshold=2)


@pytest.mark.parametrize("dim", [[0], [3]])
def test_sum_int32_requires_fp32_dest_acc(device, expect_error, dim):
    x = ttnn.from_torch(
        torch.randint(-1000, 1000, (4, 8, 32, 32), dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    config = ttnn.init_device_compute_kernel_config(device.arch(), fp32_dest_acc_en=False)
    with expect_error(RuntimeError, "requires fp32_dest_acc_en=true"):
        ttnn.sum(x, dim=dim, keepdim=True, compute_kernel_config=config)


@pytest.mark.parametrize("op", [ttnn.sum, ttnn.mean])
def test_reduce_rank0_dim(device, op):
    torch_input = torch.tensor(3.0, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.to_torch(op(input_tensor, dim=0))

    assert torch.equal(output_tensor, torch_input)


@pytest.mark.parametrize("shape, dim", [((2, 1, 64, 64), [0, 1]), ((2, 1, 64, 64), [1, 2]), ((1, 3, 1, 64), [0, 2])])
@pytest.mark.parametrize("keepdim", [True, False])
def test_sum_size_one_dims(device, shape, dim, keepdim):
    torch.manual_seed(0)
    torch_input = torch.randint(-8, 8, shape, dtype=torch.int32)
    torch_output = torch.sum(torch_input, dim=dim, keepdim=keepdim)

    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.to_torch(ttnn.sum(input_tensor, dim=dim, keepdim=keepdim))

    assert torch.equal(output_tensor, torch_output)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32, ttnn.int32])
def test_sum_nc_ignores_tile_padding(device, dtype):
    dim = [0, 1]
    torch.manual_seed(0)
    N, C, H, W = 3, 7, 37, 63
    torch_dtype = {ttnn.bfloat16: torch.bfloat16, ttnn.bfloat8_b: torch.bfloat16, ttnn.float32: torch.float32}.get(
        dtype, torch.int32
    )
    torch_input = torch.randint(-8, 8, (N, C, H, W), dtype=torch.int32).to(torch_dtype)
    torch_output = torch.sum(torch_input.double(), dim=dim, keepdim=True).to(torch_dtype)

    padded = torch.full((N, C, 64, 64), TEST_PADDING_VALUE, dtype=torch_dtype)
    padded[:, :, :H, :W] = torch_input
    input_tensor = ttnn.from_torch(padded, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.reshape(input_tensor, ttnn.Shape([N, C, H, W]), ttnn.Shape([N, C, 64, 64]))
    output_tensor = ttnn.to_torch(ttnn.sum(input_tensor, dim=dim, keepdim=True))

    assert torch.equal(output_tensor, torch_output)


@pytest.mark.parametrize(
    "shape, dim, dtype",
    [
        ((8, 16, 64, 64), [0], ttnn.bfloat16),
        ((7, 9, 64, 64), [0, 1], ttnn.float32),
        ((3, 7, 100, 100), [1], ttnn.bfloat16),
        ((8, 16, 64, 64), [1, 3], ttnn.float32),
        ((8, 16, 64, 64), [0], ttnn.int32),
    ],
)
def test_sum_nc_scalar(device, shape, dim, dtype):
    torch.manual_seed(0)
    scalar = 3.0
    if dtype == ttnn.int32:
        torch_input = torch.randint(-1000, 1000, shape, dtype=torch.int32)
    else:
        torch_input = torch.randn(shape) * 0.25 + 1.0
    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    device_input = ttnn.to_torch(input_tensor)
    if dtype != ttnn.int32:
        device_input = device_input.float()
    torch_output = torch.sum(device_input, dim=dim, keepdim=True) * int(scalar)

    output_tensor = ttnn.to_torch(ttnn.sum(input_tensor, dim=dim, keepdim=True, scalar=scalar))

    if dtype == ttnn.int32:
        assert torch.equal(output_tensor, torch_output)
    elif dtype == ttnn.float32:
        assert_with_ulp(expected_result=torch_output, actual_result=output_tensor, ulp_threshold=8)
    else:
        assert_allclose(torch_output.float(), output_tensor.float(), rtol=1e-2, atol=0)


@pytest.mark.parametrize("shape, dim, keepdim", [((8, 16, 64, 64), [0], True), ((3, 7, 37, 63), [1, 2, 3], False)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
def test_sum_preallocated_output(device, shape, dim, keepdim, dtype):
    torch.manual_seed(0)
    torch_dtype = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}.get(dtype, torch.int32)
    input_tensor = ttnn.from_torch(
        torch.randint(-8, 8, shape).to(torch_dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    expected = ttnn.to_torch(ttnn.sum(input_tensor, dim=dim, keepdim=keepdim))

    output = ttnn.from_torch(
        torch.zeros(expected.shape, dtype=torch_dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    result = ttnn.sum(input_tensor, dim=dim, keepdim=keepdim, output=output)

    assert result.buffer_address() == output.buffer_address()
    assert torch.equal(ttnn.to_torch(output), expected)


def test_sum_preallocated_output_shape_mismatch(device, expect_error):
    input_tensor = ttnn.from_torch(
        torch.zeros(8, 16, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    output = ttnn.from_torch(torch.zeros(1, 16, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not match the reduced shape"):
        ttnn.sum(input_tensor, dim=0, keepdim=True, output=output)


@pytest.mark.parametrize(
    "shape, dim",
    [
        ((1, 1, 1, 64), -1),
        ((1, 2, 5, 128), -1),
        ((1, 1, 64, 5), -2),
        ((64,), 0),
    ],
)
@pytest.mark.parametrize("reduce_name", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_reduce_unreduced_axis_padding_ignored(device, shape, dim, reduce_name, dtype):
    """Non-zero tile padding on an unreduced axis must not contaminate valid outputs when fill_pad is skipped."""
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch_input = (torch.randn(shape, dtype=torch.float32) * 2.0).to(torch_dtype)
    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    # Poison implicit tile padding on the unreduced axis so any leakage into valid lanes fails immediately.
    if len(shape) >= 2:
        pad_value = -1e4 if reduce_name == "min" else 1e4
        input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, pad_value)

    ttnn_op = getattr(ttnn, reduce_name)
    output_tensor = ttnn.to_torch(ttnn_op(input_tensor, dim=dim, keepdim=True))

    ref_input = torch_input.float()
    if reduce_name == "sum":
        expected = torch.sum(ref_input, dim=dim, keepdim=True)
    elif reduce_name == "mean":
        expected = torch.mean(ref_input, dim=dim, keepdim=True)
    elif reduce_name == "max":
        expected = torch.amax(ref_input, dim=dim, keepdim=True)
    else:
        expected = torch.amin(ref_input, dim=dim, keepdim=True)

    if dtype == ttnn.float32:
        if device.arch() == ttnn.device.Arch.QUASAR:
            assert_allclose(expected, output_tensor.float(), rtol=1e-2, atol=1e-2)
        else:
            assert_allclose(expected, output_tensor.float(), rtol=1e-4, atol=1e-4)
    else:
        assert_allclose(expected, output_tensor.float(), rtol=2e-2, atol=2e-2)
