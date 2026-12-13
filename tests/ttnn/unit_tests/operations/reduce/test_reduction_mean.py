# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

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
            "dtype": {"bf16": ttnn.bfloat16, "fp32": ttnn.float32},
            "keepdim": [True, False],
            "dim": [-1, -2],
            "w": [32, 64, 31, 63],
            "h": [32, 64, 41, 37],
            "batch_size": [1, 16],
        },
        keep=lambda batch_size, h, w, **_: batch_size == 16 and h in (64, 41) and w in (64, 31),
    )
)
def test_mean(device, batch_size, h, w, dim, keepdim, dtype):
    torch.manual_seed(0)

    if dtype == ttnn.float32:
        # FLOAT32 defaults to the accurate SFPU path, so it gets far tighter thresholds than the FPU BF16 path.
        torch_input_tensor = torch_random((batch_size, h, w), -1, 1, dtype=torch.float32)
        torch_output_tensor = torch.mean(torch_input_tensor, dim=dim, keepdim=keepdim)
    else:
        torch_input_tensor = torch_random((batch_size, h, w), -1, 1, dtype=torch.bfloat16)
        torch_output_tensor = torch.mean(torch_input_tensor, dim=dim, keepdim=keepdim, dtype=torch.bfloat16)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)

    output_tensor = ttnn.mean(input_tensor, dim=dim, keepdim=keepdim)
    assert output_tensor.memory_config() == input_tensor.memory_config()
    output_tensor = ttnn.to_torch(output_tensor)

    # test for equivalance
    if dtype == ttnn.float32:
        assert_numeric_metrics(
            torch_output_tensor,
            output_tensor,
            pcc_threshold=0.9999,
            rtol=0.01,
            atol=1e-4,
            frobenius_threshold=0.001,
            check_ulp=False,
        )
    else:
        assert_numeric_metrics(
            torch_output_tensor,
            output_tensor,
            pcc_threshold=0.999,
            rtol=0.118,
            atol=0.002,
            frobenius_threshold=0.005,
            check_ulp=False if dim == -2 else True,
        )


@pytest.mark.parametrize(
    *merge_gate_subset(
        {
            "dtype": {"bf16": ttnn.bfloat16, "fp32": ttnn.float32},
            "keepdim": [True, False],
            "dim": [0, 1, 2, 3, [0, 1], [2, 3], [0, 1, 2]],
            "shape": [(2, 3, 4, 5), (7, 17, 41, 31)],
        },
        keep=lambda shape, dim, keepdim, dtype: shape == (7, 17, 41, 31)
        and (
            (dtype == ttnn.bfloat16 and keepdim and dim in (0, 2, 3, [2, 3], [0, 1, 2]))
            or (dtype == ttnn.float32 and not keepdim and dim in (3, [0, 1, 2]))
        ),
    )
)
def test_mean_scaling(device, shape, dim, keepdim, dtype):
    """Ones input → uniform mean; check the exact result via ULP (both dtypes)."""
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch_input_tensor = torch.ones(shape, dtype=torch_dtype)
    torch_output_tensor = torch.mean(torch_input_tensor, dim=dim, keepdim=keepdim, dtype=torch_dtype)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)

    output_tensor = ttnn.mean(input_tensor, dim=dim, keepdim=keepdim)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_ulp(expected_result=torch_output_tensor, actual_result=output_tensor, ulp_threshold=1)


@pytest.mark.parametrize("shape", [(2, 3, 4, 5), (7, 17, 41, 31)])
@pytest.mark.parametrize("dim", [0, 1, 2, 3, [0, 1], [2, 3], [0, 1, 2]])
@pytest.mark.parametrize("scalar", [2.0])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_mean_scaling_factor(device, shape, dim, scalar, dtype):
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch_input_tensor = torch.ones(shape, dtype=torch_dtype)
    torch_output_tensor = torch.mean(torch_input_tensor, dim=dim, dtype=torch_dtype)
    torch_output_tensor = torch_output_tensor * scalar

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)

    output_tensor = ttnn.mean(input_tensor, dim=dim, scalar=scalar)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_ulp(expected_result=torch_output_tensor, actual_result=output_tensor, ulp_threshold=1)


def test_mean_hw_bf16(device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("Quasar has no SFPU reduce. Tracked in https://github.com/tenstorrent/tt-metal/issues/54145")
    torch_input = torch.full((1, 1, 32, 64), 1024.0, dtype=torch.bfloat16)
    torch_input[0, 0, 16:] = -1024.0
    torch_input[0, 0, 16:, 0] = -1020.0
    torch_output = torch.mean(torch_input.double(), dim=[2, 3], keepdim=True).to(torch.bfloat16)

    input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.mean(input_tensor, dim=[2, 3], keepdim=True)

    assert torch.equal(ttnn.to_torch(output_tensor), torch_output)


@pytest.mark.parametrize(
    *merge_gate_subset(
        {
            "dtype": {"bf16": ttnn.bfloat16, "fp32": ttnn.float32},
            "keepdim": [True, False],
            "mem_config": [None, ttnn.DRAM_MEMORY_CONFIG, "block", "height"],
        },
        keep=lambda mem_config, keepdim, dtype: mem_config in ("block", "height")
        and ((dtype == ttnn.bfloat16 and keepdim) or (dtype == ttnn.float32 and not keepdim)),
    )
)
def test_mean_shard(device, mem_config, keepdim, dtype):
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    if mem_config == "height":
        # Height 100 is intentionally non-tile-aligned (not a multiple of 32).
        # Physical height pads to 128, so shard height 32 across 4 cores is valid.
        # After reducing dim=-1 with keepdim=False the output shape is (1, 100),
        # which exercises reshape_tiled's shard spec recomputation for HEIGHT_SHARDED.
        torch_input_tensor = torch.randn(1, 100, 160, dtype=torch_dtype)
        sharded_config = ttnn.create_sharded_memory_config(
            shape=(32, 160),
            core_grid=ttnn.CoreGrid(x=1, y=4),
            strategy=ttnn.ShardStrategy.HEIGHT,
            use_height_and_width_as_shard_shape=True,
        )
    else:
        torch_input_tensor = torch.randn(1, 1024, 160, dtype=torch_dtype)
        sharded_config = ttnn.create_sharded_memory_config(
            shape=(1, 1024, 160),
            core_grid=ttnn.CoreGrid(x=5, y=8),
            strategy=ttnn.ShardStrategy.BLOCK,
            use_height_and_width_as_shard_shape=False,
        )

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=sharded_config,
    )

    if mem_config in ("block", "height"):
        memory_config = sharded_config
    else:
        memory_config = mem_config

    output_tensor = ttnn.mean(
        input_tensor,
        dim=-1,
        keepdim=keepdim,
        memory_config=memory_config,
    )
    tt_output_torch = ttnn.to_torch(output_tensor)
    torch_output = torch.mean(torch_input_tensor, -1, keepdim)
    # test for equivalance; FLOAT32 runs the accurate SFPU path, so its abs tolerance is far tighter.
    assert_numeric_metrics(
        torch_output,
        tt_output_torch,
        pcc_threshold=0.999,
        rtol=0.610,
        atol=1e-4 if dtype == ttnn.float32 else 0.002,
        frobenius_threshold=0.0055,
    )

    output_mem_config = output_tensor.memory_config()
    if mem_config == ttnn.DRAM_MEMORY_CONFIG:
        assert output_mem_config == mem_config
    else:
        assert output_mem_config.buffer_type == ttnn.BufferType.L1
        assert output_mem_config.is_sharded()


@pytest.mark.parametrize("input_shape", [(32, 32), (16, 2, 32, 3), (16, 2, 32, 24), (1, 1, 64, 64)])
@pytest.mark.parametrize("fast_and_approximate_mode", [False, True], ids=["accurate", "fast"])
def test_mean_fp32_fast_and_approximate_mode_no_dim(device, input_shape, fast_and_approximate_mode):
    """FLOAT32 mean (dim=None) with both values of fast_and_approximate_mode.
    - False (default): accurate SFPU path.
    - True: faster FPU/TF32 path.
    """
    torch.manual_seed(1)

    torch_input_tensor = torch.rand(input_shape, dtype=torch.float32)
    torch_output_tensor = torch.mean(torch_input_tensor.to(torch.float64)).to(torch.float32)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.float32)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)

    output_tensor = ttnn.mean(input_tensor, dim=None, fast_and_approximate_mode=fast_and_approximate_mode)
    output_tensor = ttnn.to_torch(ttnn.from_device(output_tensor)).reshape(torch_output_tensor.shape)

    if fast_and_approximate_mode or device.arch() == ttnn.device.Arch.QUASAR:
        assert_allclose(torch_output_tensor, output_tensor, rtol=1e-2, atol=1e-2)
    else:
        assert_with_ulp(expected_result=torch_output_tensor, actual_result=output_tensor, ulp_threshold=2)


def test_mean_multi_axis_bf16(device):
    torch_input = torch.full((1, 2, 32, 64), 1024.0, dtype=torch.bfloat16)
    torch_input[0, 1] = -1024.0
    torch_input[0, 1, :, 0] = -1020.0
    torch_output = torch.mean(torch_input.double(), dim=[1, 3], keepdim=True).to(torch.bfloat16)

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True
    )
    input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.mean(input_tensor, dim=[1, 3], keepdim=True, compute_kernel_config=compute_kernel_config)

    assert torch.equal(ttnn.to_torch(output_tensor), torch_output)


@pytest.mark.parametrize("dim", [None, [0, 1, 2, 3]])
@pytest.mark.parametrize(
    "shape, layout",
    [
        ((1, 2, 32, 64), ttnn.TILE_LAYOUT),
        ((1, 2, 32, 64), ttnn.ROW_MAJOR_LAYOUT),
        ((1, 2, 32, 2048), ttnn.TILE_LAYOUT),
        ((1, 2, 32, 2048), ttnn.ROW_MAJOR_LAYOUT),
    ],
)
def test_mean_full_tensor_bf16(device, dim, shape, layout):
    torch_input = torch.full(shape, 1024.0, dtype=torch.bfloat16)
    torch_input[0, 1] = -1024.0
    torch_input[0, 1, :, 0] = -1020.0
    torch_output = torch.mean(torch_input.double()).to(torch.bfloat16)

    input_tensor = ttnn.from_torch(torch_input, layout=layout, device=device)
    output_tensor = ttnn.mean(input_tensor, dim=dim)

    assert torch.equal(ttnn.to_torch(output_tensor).flatten(), torch_output.flatten())


# A mean over several dims counted its elements in an int, which overflows at 2^31 and flipped the mean's sign.
@pytest.mark.skipif(
    bool(os.environ.get("TT_METAL_SIMULATOR")), reason="a 4 GiB tensor is too slow on the ttsim simulator"
)
def test_mean_multi_dim_2_31_elements(device):
    input_tensor = ttnn.full(
        [1, 512, 2048, 2048], fill_value=1.0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    output_tensor = ttnn.mean(input_tensor, dim=[1, 2, 3], keepdim=True)
    input_tensor.deallocate()

    assert ttnn.to_torch(output_tensor).flatten().tolist() == [1.0]


@pytest.mark.parametrize(
    "shape, dim, dtype, keepdim, scalar",
    [
        ((8, 16, 64, 64), [0], ttnn.bfloat16, True, 1.0),
        ((8, 16, 64, 64), [1], ttnn.float32, False, 3.0),
        ((7, 9, 64, 64), [0, 1], ttnn.bfloat16, True, 3.0),
        ((7, 9, 64, 64), [0, 1], ttnn.float32, False, 1.0),
        ((3, 7, 100, 100), [1], ttnn.bfloat16, True, 3.0),
        ((8, 16, 64, 64), [0, 3], ttnn.float32, True, 3.0),
        ((8, 16, 64, 64), [1, 2, 3], ttnn.bfloat16, False, 1.0),
        ((7, 9, 64, 64), [0, 1], ttnn.bfloat8_b, True, 3.0),
        ((2, 3, 41, 64), [0, 2, 3], ttnn.bfloat8_b, True, 1.0),
        ((2, 3, 64, 64), [1, 2, 3], ttnn.bfloat8_b, False, 1.0),
    ],
)
def test_mean_nc(device, shape, dim, dtype, keepdim, scalar):
    torch.manual_seed(0)
    torch_input = torch.randn(shape) * 0.25 + 1.0
    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, float("nan"))
    torch_output = torch.mean(ttnn.to_torch(input_tensor).float(), dim=dim, keepdim=keepdim) * scalar

    output = ttnn.mean(input_tensor, dim=dim, keepdim=keepdim, scalar=scalar)
    assert output.dtype == dtype
    output_tensor = ttnn.to_torch(output)

    if dtype == ttnn.float32:
        assert_with_ulp(expected_result=torch_output, actual_result=output_tensor, ulp_threshold=8)
    else:
        assert_allclose(torch_output, output_tensor.float(), rtol=1e-2, atol=0)


def bf8b_wide_intermediates_input(kind, shape, dim):
    # Alternating reduced N/C slices hold `big` or `small`. With S such slices, the partial sum after the N/C stage is:
    # "lanes": rows [+-512S, -+512S, S/2, ...], whose S/2 lanes a shared BFLOAT8_B exponent flushes before H/W.
    # "rows": rows [+-512S, S/2, ...], whose W sums +-512S + 15.5S a BFLOAT8_B W step rounds before H cancels them.
    # "slices": per-slice H*W sums H*W + 1 and -H*W, whose +1 a BFLOAT8_B H/W step rounds away before N/C.
    rank, (h, w) = len(shape), shape[-2:]
    nc_dims = [d for d in range(rank - 2) if dim is None or d in dim]
    odd = sum(torch.arange(shape[d]).reshape([-1 if i == d else 1 for i in range(rank)]) for d in nc_dims) % 2
    row_sign = 1 - 2 * (torch.arange(h) % 2).reshape(h, 1)
    big, small = torch.zeros(h, w), torch.ones(h, w)
    if kind == "lanes":
        big[:, :1], big[:, 1:2], small[:, :2] = 1024 * row_sign, -1024 * row_sign, 0
    elif kind == "rows":
        big[:, :1], small[:, :1] = 1024 * row_sign, 0
    else:
        big, small = torch.ones(h, w), -small
        big[0, 0] = 2
    return torch.where(odd.bool(), small, big).expand(shape).contiguous()


# Input and exact mean are both representable in BFLOAT8_B, so only a narrow partial result between stages can differ.
@pytest.mark.parametrize(
    "kind, shape, dim",
    [
        ("lanes", (2, 4, 64, 64), [1, 2]),
        ("lanes", (2, 4, 64, 64), [0, 1, 3]),
        ("lanes", (8, 64, 64), [0, 1]),
        ("rows", (2, 4, 64, 64), None),
        ("slices", (2, 1, 64, 64), None),
        ("slices", (1, 4, 128, 64), [1, 2, 3]),
    ],
)
def test_mean_bf8b_wide_intermediates(device, kind, shape, dim):
    torch_input = bf8b_wide_intermediates_input(kind, shape, dim)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    assert torch.equal(ttnn.to_torch(input_tensor).float(), torch_input)
    reduce_dims = dim if dim is not None else list(range(len(shape)))
    torch_output = torch.mean(torch_input.double(), dim=reduce_dims, keepdim=True)

    output = ttnn.mean(input_tensor, dim=dim, keepdim=True)

    assert output.dtype == ttnn.bfloat8_b
    assert torch.equal(ttnn.to_torch(output).double(), torch_output)


@pytest.mark.parametrize(
    "shape, dim, dtype, keepdim",
    [
        ((2, 1, 64, 64), [0, 1], ttnn.float32, True),
        ((1, 3, 1, 64), [0, 2], ttnn.bfloat16, False),
        ((4, 1, 32, 64), [1, 3], ttnn.float32, False),
    ],
)
def test_mean_size_one_dims(device, shape, dim, dtype, keepdim):
    torch.manual_seed(0)
    scalar = 3.0
    torch_input = torch.randn(shape) * 0.25 + 1.0
    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    torch_output = torch.mean(ttnn.to_torch(input_tensor).float(), dim=dim, keepdim=keepdim) * scalar

    output_tensor = ttnn.to_torch(ttnn.mean(input_tensor, dim=dim, keepdim=keepdim, scalar=scalar))

    assert output_tensor.shape == torch_output.shape
    if dtype == ttnn.float32:
        assert_with_ulp(expected_result=torch_output, actual_result=output_tensor, ulp_threshold=8)
    else:
        assert_allclose(torch_output, output_tensor.float(), rtol=1e-2, atol=0)


@pytest.mark.parametrize("shape, dim", [((8, 16, 64, 64), [0]), ((3, 7, 37, 63), 3), ((2, 3, 32, 64), None)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_mean_preallocated_output(device, shape, dim, dtype):
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    input_tensor = ttnn.from_torch(
        torch.randn(shape).to(torch_dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    expected = ttnn.to_torch(ttnn.mean(input_tensor, dim=dim, keepdim=True))

    output = ttnn.from_torch(
        torch.zeros(expected.shape, dtype=torch_dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    result = ttnn.mean(input_tensor, dim=dim, keepdim=True, output=output)

    assert result.buffer_address() == output.buffer_address()
    assert torch.equal(ttnn.to_torch(output), expected.to(torch_dtype))


def test_mean_preallocated_output_shape_mismatch(device, expect_error):
    input_tensor = ttnn.from_torch(
        torch.zeros(8, 16, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    output = ttnn.from_torch(torch.zeros(1, 16, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not match the reduced shape"):
        ttnn.mean(input_tensor, dim=0, keepdim=True, output=output)


@pytest.mark.parametrize("shape, dim", [((2, 4, 64, 100), 3), ((2, 4, 64, 768), 3), ((2, 4, 100, 64), 2)])
def test_mean_bf16_scaler_unbiased(device, shape, dim):
    torch.manual_seed(0)
    input_tensor = ttnn.from_torch(
        (torch.randn(shape) * 0.25 + 1).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    torch_output = ttnn.to_torch(input_tensor).double().mean(dim=dim, keepdim=True)

    output_tensor = ttnn.to_torch(ttnn.mean(input_tensor, dim=dim, keepdim=True)).double()

    # A 1/N truncated to bf16 biases every output by the same relative amount, up to ~5e-3.
    assert ((output_tensor - torch_output) / torch_output).mean().abs() < 1e-3
