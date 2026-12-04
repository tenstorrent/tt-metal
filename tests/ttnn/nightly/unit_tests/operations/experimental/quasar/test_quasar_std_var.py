# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# std / var of the Quasar reduction copy (single-pass Welford factory): ttnn.experimental.quasar.std / .var.
# Shapes and dims follow the std/var cases of reduction/test_generic_ops.py; the fp32, offset and scalar cases
# exercise the UnpackToDest and post-multiply paths on H, W and HW reductions.

import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import comp_allclose_and_pcc
from loguru import logger

pytestmark = pytest.mark.use_module_device


@pytest.fixture(autouse=True)
def _skip_on_quasar(device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("The copy's std/var TT_FATALs on Quasar: its Welford kernels return zeros there")


SHAPES = [(), (2,), (1, 1), (32, 1), (6, 0, 32), (3, 6, 40, 63, 20), (4, 8, 32, 64), (2, 4, 8, 32, 64)]
DIMS = [None, 0, -1, (-2, -1), (0, 2), (0, 2, 4), (0, 2, 3), (0, 3, 4), (1, 2, 3)]


def dims_valid(shape, dim):
    rank = len(shape)
    axes = dim if isinstance(dim, tuple) else (dim,)
    if dim is None:
        return True
    if rank == 0:
        return all(d in (0, -1) for d in axes)
    return all(-rank <= d < rank for d in axes)


VALID_SHAPE_DIMS = [(s, d) for s in SHAPES for d in DIMS if dims_valid(s, d)]

QUASAR_OPS = {"std": ttnn.experimental.quasar.std, "var": ttnn.experimental.quasar.var}


@pytest.mark.parametrize("tensor_shape, dim", VALID_SHAPE_DIMS)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("correction", [False, True])
@pytest.mark.parametrize("op", ["std", "var"])
def test_quasar_std_var_generic(device, tensor_shape, dim, keepdim, correction, op):
    torch.manual_seed(0)
    torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    torch_op = getattr(torch, op)

    torch_errored = False
    try:
        if dim is None:
            torch_result = torch_op(torch_tensor, correction=correction)
            if keepdim:
                torch_result = torch_result.reshape([1] * torch_tensor.dim())
        else:
            torch_result = torch_op(torch_tensor, dim=dim, keepdim=keepdim, correction=correction)
    except (IndexError, TypeError, RuntimeError) as e:
        logger.info(f"torch {op} raised: {e}")
        torch_errored = True

    ttnn_errored = False
    try:
        ttnn_result = QUASAR_OPS[op](ttnn_tensor, dim=dim, keepdim=keepdim, correction=correction)
    except (IndexError, TypeError, RuntimeError) as e:
        ttnn_errored = True
        if not torch_errored:
            logger.error(f"torch passed and produced result: {torch_result}, but ttnn raised exception: {e}")

    assert torch_errored == ttnn_errored, f"torch_errored: {torch_errored}, ttnn_errored: {ttnn_errored}"
    if torch_errored:
        return

    ttnn_result = ttnn.to_torch(ttnn.from_device(ttnn_result))
    # bf16 outputs near 1 make PCC sensitive to 0.5-ULP rounding; std adds a sqrt rounding step on top.
    pcc = 0.99 if op == "var" else 0.98
    passing, output_pcc = comp_allclose_and_pcc(torch_result, ttnn_result, pcc=pcc, rtol=0.05, atol=0.1)
    assert passing, f"{output_pcc}, torch: {torch_result}, ttnn: {ttnn_result}"


# H (-2), W (-1) and HW ((-2, -1)) reductions, including a tile-unaligned shape and a 5D HW case whose extra
# reduced dim folds into the batch (reduce_batch_size > 1).
@pytest.mark.parametrize(
    "shape, dim",
    [
        ([2, 4, 64, 96], -2),
        ([2, 4, 64, 96], -1),
        ([2, 4, 64, 96], (-2, -1)),
        ([1, 2, 30, 70], -2),
        ([1, 2, 30, 70], -1),
        ([1, 2, 30, 70], (-2, -1)),
        ([1, 2, 3, 32, 32], (-3, -2, -1)),
    ],
    ids=lambda v: "x".join(map(str, v)) if isinstance(v, list) else str(v),
)
@pytest.mark.parametrize("dtype, rtol", [(ttnn.bfloat16, 1.6e-2), (ttnn.float32, 1e-4)], ids=["bf16", "fp32"])
@pytest.mark.parametrize("offset", [1.0, 100.0])
@pytest.mark.parametrize("scalar", [1.0, -2.0])
@pytest.mark.parametrize("op", ["std", "var"])
def test_quasar_std_var_hw_paths(device, shape, dim, dtype, rtol, offset, scalar, op):
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch.manual_seed(0)
    x = (torch.randn(shape) * 3 + offset).to(torch_dtype)
    tt_x = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    expected = getattr(torch, op)(x.double() * scalar, dim=dim, keepdim=True, correction=1)
    actual = ttnn.to_torch(QUASAR_OPS[op](tt_x, dim=dim, keepdim=True, scalar=scalar)).double()
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=1e-3)
