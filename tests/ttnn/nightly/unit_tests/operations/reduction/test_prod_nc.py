# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose_and_pcc, skip_for_blackhole
from tests.ttnn.nightly.unit_tests.operations.reduction.utility_functions import ttnn_prod

# Module-scoped device: these tests all run with the default device config, so the device is
# opened once per file instead of once per test case.
pytestmark = pytest.mark.use_module_device

TILE_HEIGHT = 32
TILE_WIDTH = 32


def get_tensors(input_shape, output_shape, device, npu_dtype=ttnn.bfloat16):
    torch.manual_seed(2023)
    cpu_dtype = torch.float32 if npu_dtype == ttnn.float32 else torch.bfloat16
    npu_layout = ttnn.TILE_LAYOUT

    torch_input = torch.randint(-100, 100, input_shape, dtype=cpu_dtype)
    torch_output = torch.randint(-100, 100, output_shape, dtype=cpu_dtype)

    tt_input = ttnn.Tensor(torch_input, npu_dtype).pad_to_tile(float("nan")).to(npu_layout).to(device)
    tt_output = ttnn.Tensor(torch_output, npu_dtype).pad_to_tile(float("nan")).to(npu_layout).to(device)

    return tt_input, tt_output, torch_input


@pytest.mark.parametrize(
    "input_shape",
    (
        ([2, 3, TILE_HEIGHT * 6 - 1, TILE_WIDTH * 7 - 1]),
        ([9, 16, TILE_HEIGHT * 13 - 1, TILE_WIDTH * 19 - 1]),
        ([4, 3, TILE_HEIGHT * 3 - 1, TILE_WIDTH * 11 - 1]),
        ([1, 1, TILE_HEIGHT - 1, TILE_WIDTH - 1]),
        ([4, 4, TILE_HEIGHT * 9 - 1, TILE_WIDTH * 12 - 1]),
        ([4, 4, TILE_HEIGHT * 12 - 1, TILE_WIDTH * 9 - 1]),
        ([8, 8, TILE_HEIGHT * 4 - 1, TILE_WIDTH * 4 - 1]),
    ),
    ids=[
        "2, 3, TILE_HEIGHT * 6 - 1, TILE_WIDTH * 7 - 1",
        "9, 16, TILE_HEIGHT * 13 - 1, TILE_WIDTH * 19 - 1",
        "4, 3, TILE_HEIGHT * 9 - 1, TILE_WIDTH * 11 - 1",
        "1, 1, TILE_HEIGHT-1,TILE_WIDTH - 1",
        "4, 4, TILE_HEIGHT * 9 - 1, TILE_WIDTH * 12 - 1",
        "4, 4, TILE_HEIGHT * 12 - 1, TILE_WIDTH * 9 - 1",
        "8, 8, TILE_HEIGHT * 4 - 1, TILE_WIDTH * 4 - 1",
    ],
)
@pytest.mark.parametrize(
    "dims",
    (
        [
            0,
        ],
        [
            1,
        ],
    ),
    ids=["0", "1"],
)
@pytest.mark.parametrize("npu_dtype", (ttnn.bfloat16, ttnn.float32), ids=["bfloat16", "float32"])
# Support for dim 2,3 in composite_ops
def test_prod_dims(input_shape, dims, npu_dtype, device):
    output_shape = input_shape.copy()

    for dim in dims:
        output_shape[dim] = 1

    tt_input, tt_output, torch_input = get_tensors(input_shape, output_shape, device, npu_dtype)

    torch_output = torch.prod(torch_input, dims[0], True)

    cpu_layout = ttnn.ROW_MAJOR_LAYOUT
    tt_output_cpu = ttnn_prod(tt_input, tt_output, dims=dims).cpu().to(cpu_layout).to_torch()

    rtol = atol = 0.1
    passing, output_pcc = comp_allclose_and_pcc(torch_output, tt_output_cpu, pcc=0.999, rtol=rtol, atol=atol)

    logger.info(f"Out passing={passing}")
    logger.info(f"Output pcc={output_pcc}")

    assert passing


DIM_PATH_BLOCK_FLOAT_SUPPORT = {
    ttnn.bfloat8_b: True,
    ttnn.bfloat4_b: False,
}
_dim_supported = [d for d, ok in DIM_PATH_BLOCK_FLOAT_SUPPORT.items() if ok]
_dim_unsupported = [d for d, ok in DIM_PATH_BLOCK_FLOAT_SUPPORT.items() if not ok]


@pytest.mark.parametrize("npu_dtype", _dim_supported, ids=lambda d: d.name.lower())
@pytest.mark.parametrize("dim", (0, 1, 2, 3))
def test_prod_dims_block_float(dim, npu_dtype, device):
    # Mostly-ones input with a few 2.0s: exact in block-float, product stays a small power of two.
    torch.manual_seed(2023)
    torch_input = torch.ones([2, 3, TILE_HEIGHT, TILE_WIDTH * 2], dtype=torch.float32)
    torch_input.view(-1)[::13][:8] = 2.0

    tt_input = ttnn.from_torch(torch_input, dtype=npu_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = ttnn.prod(tt_input, dim=dim)
    assert tt_output.dtype == npu_dtype, f"expected {npu_dtype} result, got {tt_output.dtype}"

    out = ttnn.to_torch(tt_output)
    ref = torch.prod(torch_input, dim=dim)
    ref = ttnn.to_torch(ttnn.from_torch(ref, dtype=npu_dtype, layout=ttnn.TILE_LAYOUT, device=device))
    assert torch.allclose(out, ref, atol=1e-2), f"dim={dim} {npu_dtype}: expected {ref}, got {out}"


# Bounds as in test_prod_all.py: float32 meets the numerics spec's 1e-5 relative bound; bfloat16 is
# one rounding of the result.
DIM_ACCURACY_REL_BOUND = {ttnn.float32: 1e-05, ttnn.bfloat16: 1e-02}


@pytest.mark.parametrize("npu_dtype", (ttnn.float32, ttnn.bfloat16), ids=["float32", "bfloat16"])
@pytest.mark.parametrize("num_factors", (64, 1024))
@pytest.mark.parametrize("dim", (0, 1, 2, 3))
def test_prod_dim_accuracy(dim, num_factors, npu_dtype, device):
    torch.manual_seed(0)
    shape = [2, 2, TILE_HEIGHT, TILE_WIDTH]
    shape[dim] = num_factors
    torch_input = torch.empty(shape).uniform_(0.9, 1.1)

    cpu_dtype = torch.float32 if npu_dtype == ttnn.float32 else torch.bfloat16
    golden = torch.prod(torch_input.to(cpu_dtype).to(torch.float64), dim=dim)
    tt_input = ttnn.from_torch(torch_input, dtype=npu_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.to_torch(ttnn.prod(tt_input, dim=dim)).to(torch.float64)

    rel_error = ((out - golden) / golden).abs().max().item()
    logger.info(f"dim={dim} num_factors={num_factors} {npu_dtype}: max relative error {rel_error}")
    bound = DIM_ACCURACY_REL_BOUND[npu_dtype]
    assert rel_error <= bound, f"max relative error {rel_error} exceeds {bound}"


def _quasar_rejects(npu_dtype, fast_and_approximate_mode, fp32_dest_acc_en):
    return not fp32_dest_acc_en and (npu_dtype == ttnn.float32 or not fast_and_approximate_mode)


def _prod_compute_kernel_config(device, fp32_dest_acc_en):
    # prod's default config with only fp32_dest_acc_en changed.
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=(
            ttnn.MathFidelity.HiFi3 if device.arch() == ttnn.device.Arch.WORMHOLE_B0 else ttnn.MathFidelity.HiFi4
        ),
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )


@pytest.mark.parametrize(
    "npu_dtype, fast_and_approximate_mode, fp32_dest_acc_en",
    (
        (ttnn.float32, False, True),
        (ttnn.float32, True, True),
        (ttnn.float32, True, False),
        (ttnn.bfloat16, False, True),
        (ttnn.bfloat16, False, False),
        (ttnn.bfloat16, True, True),
        (ttnn.bfloat16, True, False),
    ),
    ids=[
        "float32-sfpu",
        "float32-fpu",
        "float32-fpu-dest16",
        "bfloat16-sfpu",
        "bfloat16-sfpu-dest16",
        "bfloat16-fpu",
        "bfloat16-fpu-dest16",
    ],
)
@pytest.mark.parametrize("dim", (None, 0, -1), ids=["all", "dim0", "dim-1"])
def test_prod_compute_paths_exact(dim, npu_dtype, fast_and_approximate_mode, fp32_dest_acc_en, device):
    if device.arch() == ttnn.device.Arch.QUASAR and _quasar_rejects(
        npu_dtype, fast_and_approximate_mode, fp32_dest_acc_en
    ):
        pytest.skip("rejected on Quasar, see test_prod_quasar_requires_fp32_dest")
    # Factors of 0.5, 1 and 2 multiply exactly on every path, so any mismatch is a wrong product.
    torch.manual_seed(0)
    shape = [8, 1, TILE_HEIGHT, TILE_WIDTH] if dim == 0 else [1, 1, TILE_HEIGHT, 2 * TILE_WIDTH]
    torch_input = torch.ones(shape)
    flat = torch_input.view(-1)
    num_set = 16 if dim is None else flat.numel() // 2
    flat[torch.randperm(flat.numel())[:num_set]] = torch.tensor([0.5, 2.0])[torch.randint(0, 2, (num_set,))]
    golden = torch.prod(torch_input) if dim is None else torch.prod(torch_input, dim=dim)

    tt_input = ttnn.from_torch(torch_input, dtype=npu_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.prod(
        tt_input,
        dim=dim,
        compute_kernel_config=_prod_compute_kernel_config(device, fp32_dest_acc_en),
        fast_and_approximate_mode=fast_and_approximate_mode,
    )
    torch_output = ttnn.to_torch(out).to(torch.float32).reshape(golden.shape)
    assert torch.equal(torch_output, golden), f"{(torch_output != golden).sum().item()} products differ"


@pytest.mark.parametrize("dim", (None, 0), ids=["all", "dim0"])
def test_prod_float32_sfpu_requires_fp32_dest(dim, device, expect_error):
    tt_input = ttnn.from_torch(
        torch.ones([2, 1, TILE_HEIGHT, TILE_WIDTH]), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "needs fp32_dest_acc_en=True"):
        ttnn.prod(
            tt_input,
            dim=dim,
            compute_kernel_config=_prod_compute_kernel_config(device, fp32_dest_acc_en=False),
            fast_and_approximate_mode=False,
        )


@pytest.mark.parametrize(
    "npu_dtype, fast_and_approximate_mode",
    ((ttnn.float32, True), (ttnn.bfloat16, False)),
    ids=["float32-fpu-dest16", "bfloat16-sfpu-dest16"],
)
def test_prod_quasar_requires_fp32_dest(npu_dtype, fast_and_approximate_mode, device, expect_error):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip("Quasar only")
    tt_input = ttnn.from_torch(
        torch.ones([2, 1, TILE_HEIGHT, TILE_WIDTH]), dtype=npu_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "on Quasar needs fp32_dest_acc_en=True"):
        ttnn.prod(
            tt_input,
            dim=0,
            compute_kernel_config=_prod_compute_kernel_config(device, fp32_dest_acc_en=False),
            fast_and_approximate_mode=fast_and_approximate_mode,
        )
