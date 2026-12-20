# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn
import pytest

from tests.ttnn.utils_for_testing import assert_equal, assert_with_ulp
from math import isnan


def torch_equal_nan(a, b):
    return torch.all((a == b) | (torch.isnan(a) & torch.isnan(b)))


def make_condition_tensor(shape, dtype, condition, stride=8):
    C = torch.ones(shape, dtype=dtype) * condition
    C_flat = C.flatten()
    C_flat[::stride] = 1 - condition
    return C_flat.reshape(shape)


# TTT,  // tensor-tensor-tensor
# TTS,  // tensor-tensor-scalar
# TST,  // tensor-scalar-tensor
# TSS,  // tensor-scalar-scalar


@pytest.mark.parametrize(
    "c_shape, t_shape, f_shape",
    [
        ((1, 1, 32, 32), (1, 1, 32, 32), (1, 1, 32, 32)),  # LLK
        ((2, 3, 64, 128), (2, 3, 64, 128), (2, 3, 64, 128)),  # LLK
        ((3, 2, 3, 64, 128), (3, 2, 3, 64, 128), (3, 2, 3, 64, 128)),  # LLK
        ((1, 1, 1024, 1024), (1, 1, 1024, 1), (1, 1, 1024, 1024)),  # A, Bcol, C
        ((1, 1, 1024, 1), (1, 1, 1024, 1024), (1, 1, 1024, 1024)),  # Acol, B, C
        ((1, 1, 1024, 1024), (1, 1, 1024, 1024), (1, 1, 1024, 1)),  # A, B, Ccol
        ((4, 1, 1, 1, 128, 128), (4, 2, 2, 2, 128, 128), (4, 1, 2, 1, 128, 1)),
        ((1, 1, 64, 1), (1, 1, 64, 64), (1, 1, 64, 64)),  # Acol, B, C
        ((1, 1, 1, 1024), (1, 1, 1024, 1024), (1, 1, 1, 1024)),  # Arow, B, Crow
        ((1, 1, 1024, 1024), (1, 1, 1, 1024), (1, 1, 1, 1024)),  # A, Brow, Crow
        ((256,), (256,), (256,)),  # LLK
        # Bcast cases for dims -5, -4, -3 (outer dims)
        ((128, 128), (2, 2, 2, 128, 128), (2, 1, 128, 128)),
        ((1, 2, 3, 4, 128, 128), (128, 128), (128, 128)),
        ((4, 1, 1, 1, 128, 128), (4, 2, 2, 2, 128, 128), (4, 1, 2, 1, 128, 128)),
        # Bcast cases for dim -6 (rank 6)
        ((2, 1, 3, 4, 128, 128), (1, 1, 3, 4, 128, 128), (1, 1, 3, 4, 128, 128)),
        # Scalar Bcast cases
        ((3, 2, 3, 64, 128), (3, 2, 3, 1, 1), (3, 2, 3, 1, 1)),  # LLK
        # Scalar Bcast cases with  outer dims bcast (-5, -4, -3)
        ((1, 2, 3, 4, 128, 128), (1, 1), (1, 1)),
        ((4, 2, 2, 2, 1, 1), (4, 1, 1, 1, 128, 128), (4, 1, 2, 1, 1, 1)),
    ],
)
# The scalar is a runtime arg excluded from the program hash, and its packing is checked bitwise in
# test_ternary_category1_float32.py::test_where_scalar_branch, so one value covers the dispatch path.
@pytest.mark.parametrize("scalar", [15.5])
@pytest.mark.parametrize("variant", ["TTS", "TST", "TTT"])
@pytest.mark.parametrize("condition", [1, 0])
def test_ttnn_where(c_shape, t_shape, f_shape, scalar, variant, condition, device):
    torch.manual_seed(0)
    C = torch.ones(c_shape, dtype=torch.float32) * condition
    if variant == "TTS":
        T = torch.randn(t_shape, dtype=torch.float32)
        F = scalar
    elif variant == "TST":
        T = scalar
        F = torch.randn(f_shape, dtype=torch.float32)
    elif variant == "TTT":
        T = torch.randn(t_shape, dtype=torch.float32)
        F = torch.ones(f_shape, dtype=torch.float32) * 10
    golden = torch.where(C.bool(), T, F)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    if variant == "TTS":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = scalar
    elif variant == "TST":
        ttnn_T = scalar
        ttnn_F = ttnn.from_torch(F, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    elif variant == "TTT":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = ttnn.from_torch(F, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


@pytest.mark.parametrize(
    "c_shape, t_shape, f_shape",
    [
        ((2, 3, 64, 128), (2, 3, 64, 128), (2, 3, 64, 128)),  # LLK
        ((3, 2, 3, 64, 128), (3, 2, 3, 64, 128), (3, 2, 3, 64, 128)),  # LLK
        ((256,), (256,), (256,)),  # LLK
    ],
)
@pytest.mark.parametrize("variant", ["TTS", "TST", "TTT"])
@pytest.mark.parametrize("condition", [1, 0])
@pytest.mark.parametrize("scalar", [-9])
def test_ttnn_where_int32(c_shape, t_shape, f_shape, variant, condition, scalar, device):
    torch.manual_seed(0)
    C = torch.ones(c_shape, dtype=torch.int32) * condition
    if variant == "TTS":
        T = torch.randint(-1000, 1000, t_shape, dtype=torch.int32)
        F = scalar
    elif variant == "TST":
        T = scalar
        F = torch.randint(-2000, 100, f_shape, dtype=torch.int32)
    elif variant == "TTT":
        T = torch.randint(-1000, 1000, t_shape, dtype=torch.int32)
        F = torch.randint(-2000, 100, f_shape, dtype=torch.int32)
    golden = torch.where(C.bool(), T, F)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    if variant == "TTS":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = scalar
    elif variant == "TST":
        ttnn_T = scalar
        ttnn_F = ttnn.from_torch(F, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    elif variant == "TTT":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = ttnn.from_torch(F, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F)
    result = ttnn.to_torch(ttnn_result)

    assert torch.equal(result, golden)


@pytest.mark.parametrize(
    "c_shape, t_shape, f_shape",
    [
        ((2, 3, 64, 128), (2, 3, 64, 128), (2, 3, 64, 128)),  # multi-batch, tile-aligned
        ((3, 2, 3, 64, 128), (3, 2, 3, 64, 128), (3, 2, 3, 64, 128)),  # 5D tensor
        ((256,), (256,), (256,)),  # 1D flat
    ],
)
@pytest.mark.parametrize("variant", ["TTS", "TST", "TTT"])
@pytest.mark.parametrize("condition", [1, 0])
@pytest.mark.parametrize("scalar", [9])
def test_ttnn_where_uint32(c_shape, t_shape, f_shape, variant, condition, scalar, device):
    torch.manual_seed(0)
    C = torch.ones(c_shape, dtype=torch.int32) * condition
    if variant == "TTS":
        T = torch.randint(0, 1000, t_shape, dtype=torch.int32)
        F = scalar
    elif variant == "TST":
        T = scalar
        F = torch.randint(0, 2000, f_shape, dtype=torch.int32)
    elif variant == "TTT":
        T = torch.randint(0, 1000, t_shape, dtype=torch.int32)
        F = torch.randint(0, 2000, f_shape, dtype=torch.int32)
    golden = torch.where(C.bool(), T, F).to(torch.int64) & 0xFFFFFFFF

    ttnn_C = ttnn.from_torch(C, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    if variant == "TTS":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = scalar
    elif variant == "TST":
        ttnn_T = scalar
        ttnn_F = ttnn.from_torch(F, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    elif variant == "TTT":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = ttnn.from_torch(F, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F)
    result = ttnn.to_torch(ttnn_result).to(torch.int64) & 0xFFFFFFFF

    assert torch.equal(result, golden)


@pytest.mark.parametrize(
    "tor_dtype, ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat8_b),
    ],
)
@pytest.mark.parametrize(
    "c_shape, t_shape, f_shape",
    [
        ((2, 3, 64, 128), (2, 3, 64, 128), (2, 3, 64, 128)),  # LLK
        ((3, 2, 3, 64, 128), (3, 2, 3, 64, 128), (3, 2, 3, 64, 128)),  # LLK
        ((256,), (256,), (256,)),  # LLK
    ],
)
@pytest.mark.parametrize("scalar", [-11.5])
@pytest.mark.parametrize("variant", ["TTS", "TST", "TTT"])
@pytest.mark.parametrize("condition", [1, 0])
def test_ttnn_where_bfloat8b(tor_dtype, ttnn_dtype, c_shape, t_shape, f_shape, scalar, variant, condition, device):
    torch.manual_seed(0)
    C = torch.ones(c_shape, dtype=tor_dtype) * condition
    if variant == "TTS":
        T = torch.randn(t_shape, dtype=tor_dtype)
        F = scalar
    elif variant == "TST":
        T = scalar
        F = torch.randn(f_shape, dtype=tor_dtype)
    elif variant == "TTT":
        T = torch.randn(t_shape, dtype=tor_dtype)
        F = torch.ones(f_shape, dtype=tor_dtype) * 10

    ttnn_C = ttnn.from_torch(C, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    C = ttnn.to_torch(ttnn_C)
    if variant == "TTS":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        T = ttnn.to_torch(ttnn_T)
        ttnn_F = scalar
    elif variant == "TST":
        ttnn_T = scalar
        ttnn_F = ttnn.from_torch(F, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        F = ttnn.to_torch(ttnn_F)
    elif variant == "TTT":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = ttnn.from_torch(F, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        T = ttnn.to_torch(ttnn_T)
        F = ttnn.to_torch(ttnn_F)

    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F)

    result = ttnn.to_torch(ttnn_result)
    golden = torch.where(C.bool(), T, F)

    assert torch.equal(result, golden)


def test_ttnn_where_nan(device):
    tor_dtype = torch.float32

    condition = torch.tensor([1, 0, -2, 0, 5, 0, 0, 8, 0, -1, float("inf"), float("nan")], dtype=tor_dtype)
    condition_all_ones = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=tor_dtype)
    condition_all_zeros = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=tor_dtype)

    # true and false value tensors
    true_values = torch.tensor(
        [1.0, float("nan"), 3.0, float("inf"), -float("inf"), -1.0, 0.0, -0.0, 42.49, -92.42, 111.0, 112.0],
        dtype=tor_dtype,
    )
    false_values = torch.tensor(
        [-1.0, 999.9, float("nan"), -float("inf"), float("inf"), 1.0, -0.0, 0.0, -3.14, 7.84, 222.0, 223.0],
        dtype=tor_dtype,
    )

    ttnn_condition = ttnn.from_torch(condition, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_condition_all_ones = ttnn.from_torch(
        condition_all_ones, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    ttnn_condition_all_zeros = ttnn.from_torch(
        condition_all_zeros, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )

    ttnn_true_values = ttnn.from_torch(true_values, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_false_values = ttnn.from_torch(false_values, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_result1 = ttnn.where(ttnn_condition, ttnn_true_values, ttnn_false_values)
    ttnn_result2 = ttnn.where(ttnn_condition_all_ones, ttnn_true_values, ttnn_false_values)
    ttnn_result3 = ttnn.where(ttnn_condition_all_zeros, ttnn_true_values, ttnn_false_values)

    tt_result1 = ttnn.to_torch(ttnn_result1)
    tt_result2 = ttnn.to_torch(ttnn_result2)
    tt_result3 = ttnn.to_torch(ttnn_result3)

    # where operation in torch expects condition to be a boolean dtype, in ttnn.where we follow 0's & non-zero's (0's and 1's would be ideal)
    result1 = torch.where(condition.bool(), true_values, false_values)
    result2 = torch.where(condition_all_ones.bool(), true_values, false_values)
    result3 = torch.where(condition_all_zeros.bool(), true_values, false_values)

    assert torch_equal_nan(tt_result1, result1)
    assert torch_equal_nan(tt_result2, result2)
    assert torch_equal_nan(tt_result3, result3)


@pytest.mark.parametrize("h", [32])
@pytest.mark.parametrize("w", [32])
@pytest.mark.parametrize(
    "tor_dtype, ttnn_dtype",
    [(torch.float32, ttnn.float32), (torch.int32, ttnn.int32)],
)
def test_ttnn_where_mcw(h, w, tor_dtype, ttnn_dtype, device):
    C = torch.arange(h * w, dtype=tor_dtype)
    C = (C % 2).float()  # Alternates 0, 1, 0, 1, ...
    C = C.reshape(1, 1, h, w)
    C = C.expand(1, 1, h, w).to(tor_dtype)  # Broadcast to (n, c, h, w)
    T = torch.ones(1, 1, h, w, dtype=tor_dtype) * 4.0
    F = torch.ones(1, 1, h, w, dtype=tor_dtype) * 10.0
    golden = torch.where(C != 0, T, F)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_F = ttnn.from_torch(F, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F)
    result = ttnn.to_torch(ttnn_result)

    assert torch.equal(result, golden)


def test_ttnn_where_edge_cases_bf16(device):
    tor_dtype = torch.bfloat16
    ttnn_dtype = ttnn.bfloat16

    condition = torch.tensor([1, 0, -2, 0, 5, 0, 0, 8, 0, -1, float("inf"), float("nan")], dtype=tor_dtype)
    condition_all_ones = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=tor_dtype)
    condition_all_zeros = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=tor_dtype)

    # true and false value tensors
    true_values = torch.tensor(
        [1.0, float("inf"), 3.0, float("inf"), -float("inf"), -1.0, 0.0, -0.0, 42.49, -92.42, 111.0, 112.0],
        dtype=tor_dtype,
    )
    false_values = torch.tensor(
        [-1.0, 999.9, float("inf"), -float("inf"), float("inf"), 1.0, -0.0, 0.0, -3.14, 7.84, 222.0, 223.0],
        dtype=tor_dtype,
    )

    ttnn_condition = ttnn.from_torch(condition, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_condition_all_ones = ttnn.from_torch(
        condition_all_ones, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    ttnn_condition_all_zeros = ttnn.from_torch(
        condition_all_zeros, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )

    ttnn_true_values = ttnn.from_torch(true_values, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_false_values = ttnn.from_torch(false_values, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_result1 = ttnn.where(ttnn_condition, ttnn_true_values, ttnn_false_values)
    ttnn_result2 = ttnn.where(ttnn_condition_all_ones, ttnn_true_values, ttnn_false_values)
    ttnn_result3 = ttnn.where(ttnn_condition_all_zeros, ttnn_true_values, ttnn_false_values)

    tt_result1 = ttnn.to_torch(ttnn_result1)
    tt_result2 = ttnn.to_torch(ttnn_result2)
    tt_result3 = ttnn.to_torch(ttnn_result3)

    # where operation in torch expects condition to be a boolean dtype, in ttnn.where we follow 0's & non-zero's (0's and 1's would be ideal)
    result1 = torch.where(condition.bool(), true_values, false_values)
    result2 = torch.where(condition_all_ones.bool(), true_values, false_values)
    result3 = torch.where(condition_all_zeros.bool(), true_values, false_values)

    assert torch_equal_nan(tt_result1, result1)
    assert torch_equal_nan(tt_result2, result2)
    assert torch_equal_nan(tt_result3, result3)


def test_bf8b_exponent_behaviour(device):
    tor_dtype = torch.float32
    ttnn_dtype = ttnn.bfloat8_b

    condition = torch.tensor([1, 0, -2, 0, 5, 0, 0, 8, 0, -1, 1, 1], dtype=tor_dtype)
    condition_all_ones = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=tor_dtype)
    condition_all_zeros = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=tor_dtype)

    # true and false value tensors
    true_values = torch.tensor(
        [1.0, 9090.0, 3.0, 1010.55, -1010.55, -1.0, 0.0, -0.0, 42.49, -92.42, 111.0, 112.0],
        dtype=tor_dtype,
    )
    false_values = torch.tensor(
        [-1.0, 999.9, 9090.0, -1010.55, 1010.55, 1.0, -0.0, 0.0, -3.14, 7.84, 222.0, 223.0],
        dtype=tor_dtype,
    )

    ttnn_condition = ttnn.from_torch(condition, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_condition_all_ones = ttnn.from_torch(
        condition_all_ones, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    ttnn_condition_all_zeros = ttnn.from_torch(
        condition_all_zeros, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )

    ttnn_true_values = ttnn.from_torch(true_values, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    true_values = ttnn.to_torch(ttnn_true_values)
    ttnn_false_values = ttnn.from_torch(false_values, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    false_values = ttnn.to_torch(ttnn_false_values)

    ttnn_result1 = ttnn.where(ttnn_condition, ttnn_true_values, ttnn_false_values)
    ttnn_result2 = ttnn.where(ttnn_condition_all_ones, ttnn_true_values, ttnn_false_values)
    ttnn_result3 = ttnn.where(ttnn_condition_all_zeros, ttnn_true_values, ttnn_false_values)

    tt_result1 = ttnn.to_torch(ttnn_result1)
    tt_result2 = ttnn.to_torch(ttnn_result2)
    tt_result3 = ttnn.to_torch(ttnn_result3)

    # where operation in torch expects condition to be a boolean dtype, in ttnn.where we follow 0's & non-zero's (0's and 1's would be ideal)
    result1 = torch.where(condition.bool(), true_values, false_values)
    result2 = torch.where(condition_all_ones.bool(), true_values, false_values)
    result3 = torch.where(condition_all_zeros.bool(), true_values, false_values)

    assert torch_equal_nan(tt_result1, result1)
    assert torch_equal_nan(tt_result2, result2)
    assert torch_equal_nan(tt_result3, result3)


@pytest.mark.parametrize("scalar_is_true", [False, True], ids=["tts", "tst"])
@pytest.mark.parametrize("scalar", [-1.0, 15.5, 0.3, -float("inf")])
def test_where_scalar_bf16_inputs_fp32_output(device, scalar, scalar_is_true):
    # Regression: with a float32 output, where read DEST as bf16 and packed the scalar as two bf16 halves.
    torch.manual_seed(0)
    C = (torch.rand((64, 128)) > 0.5).to(torch.bfloat16)
    T = torch.rand((64, 128), dtype=torch.bfloat16).uniform_(-100, 100)
    ttnn_C = ttnn.from_torch(C, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(torch.zeros((64, 128)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    # The scalar is rounded to bf16 (as torch promotion does), even with an fp32 output.
    scalar_bf16 = torch.tensor(scalar, dtype=torch.bfloat16).float()
    if scalar_is_true:
        ttnn.where(ttnn_C, scalar, ttnn_T, output_tensor=out)
        expected = torch.where(C.bool(), scalar_bf16, T.float())
    else:
        ttnn.where(ttnn_C, ttnn_T, scalar, output_tensor=out)
        expected = torch.where(C.bool(), T.float(), scalar_bf16)

    assert torch.equal(ttnn.to_torch(out), expected)


@pytest.mark.parametrize(
    "c_shape",
    [(2, 64, 128), (2, 64, 1), (1, 1, 1), (1, 1, 128)],
    ids=["no_bcast", "col_bcast", "scalar_bcast", "row_bcast"],
)
@pytest.mark.parametrize("c_dtype", [ttnn.bfloat16, ttnn.float32], ids=["c_bf16", "c_fp32"])
@pytest.mark.parametrize("t_dtype", [ttnn.bfloat16, ttnn.float32], ids=["t_bf16", "t_fp32"])
@pytest.mark.parametrize("f_dtype", [ttnn.bfloat16, ttnn.float32], ids=["f_bf16", "f_fp32"])
def test_where_ttt_mixed_dtypes(device, c_shape, c_dtype, t_dtype, f_dtype):
    # Regression for #60223: mixed bf16/fp32 operands must be unpacked with their own format into
    # an fp32 DEST and selected with the matching where_tile variant.
    torch.manual_seed(0)
    shape = (2, 64, 128)
    to_torch_dtype = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
    C = (torch.rand(c_shape) > 0.5).to(to_torch_dtype[c_dtype])
    T = torch.randn(shape, dtype=to_torch_dtype[t_dtype])
    F = torch.randn(shape, dtype=to_torch_dtype[f_dtype])
    ttnn_C = ttnn.from_torch(C, dtype=c_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=t_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_F = ttnn.from_torch(F, dtype=f_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    result = ttnn.to_torch(ttnn.where(ttnn_C, ttnn_T, ttnn_F))
    expected = torch.where(C.bool(), T.float(), F.float()).to(to_torch_dtype[t_dtype])

    assert result.dtype == expected.dtype
    if t_dtype == ttnn.float32:
        assert torch.equal(result, expected)
    else:
        # fp32 -> bf16 packing rounds ties away from zero, torch rounds them to even.
        assert_with_ulp(expected_result=expected, actual_result=result, ulp_threshold=1)


@pytest.mark.parametrize(
    "c_shape",
    [(2, 64, 128), (2, 64, 1), (1, 1, 1), (1, 1, 128)],
    ids=["no_bcast", "col_bcast", "scalar_bcast", "row_bcast"],
)
def test_where_ttt_bf16_inputs_fp32_output(device, c_shape):
    torch.manual_seed(0)
    shape = (2, 64, 128)
    C = (torch.rand(c_shape) > 0.5).to(torch.bfloat16)
    T = torch.randn(shape, dtype=torch.bfloat16)
    F = torch.randn(shape, dtype=torch.bfloat16)
    ttnn_C, ttnn_T, ttnn_F = (
        ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for x in (C, T, F)
    )
    out = ttnn.from_torch(torch.zeros(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn.where(ttnn_C, ttnn_T, ttnn_F, output_tensor=out)

    assert torch.equal(ttnn.to_torch(out), torch.where(C.bool(), T.float(), F.float()))


@pytest.mark.parametrize("c_dtype", [ttnn.bfloat16, ttnn.float32], ids=["c_bf16", "c_fp32"])
@pytest.mark.parametrize(
    "c_shape", [(1, 1, 64, 128), (1, 1, 64, 1), (1, 1, 1, 1)], ids=["no_bcast", "col_bcast", "scalar_bcast"]
)
def test_where_ttt_float_predicate_int32_values(device, c_dtype, c_shape):
    torch.manual_seed(0)
    shape = (1, 1, 64, 128)
    C = (torch.rand(c_shape) > 0.5).to(torch.bfloat16 if c_dtype == ttnn.bfloat16 else torch.float32)
    T = torch.randint(-(2**30), 2**30, shape, dtype=torch.int32)
    F = torch.randint(-(2**30), 2**30, shape, dtype=torch.int32)
    ttnn_C = ttnn.from_torch(C, dtype=c_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_F = ttnn.from_torch(F, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    result = ttnn.to_torch(ttnn.where(ttnn_C, ttnn_T, ttnn_F))

    assert torch.equal(result, torch.where(C.bool(), T, F))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("h, w", [[64, 128]])
@pytest.mark.parametrize("scalar", [15.5, float("nan"), float("inf"), -float("inf")])
def test_where_tts(device, dtype, h, w, scalar):
    if dtype == torch.bfloat16 and isnan(scalar):
        pytest.xfail("NaN is packed as inf for ttnn.bfloat16")

    torch.manual_seed(0)

    ttnn_dtype = ttnn.bfloat16
    if dtype == torch.float32:
        ttnn_dtype = ttnn.float32

    C = torch.rand((h, w), dtype=dtype).uniform_(-100, 100)
    T = torch.rand((h, w), dtype=dtype).uniform_(-100, 100)
    F = scalar

    C = (C > 0).float()
    ttnn_C = ttnn.from_torch(C, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    golden = torch.where(C.bool(), T, F)
    ttnn_result = ttnn.where(ttnn_C, ttnn_T, F)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("h, w", [[64, 128]])
@pytest.mark.parametrize("scalar", [15.5, float("nan"), float("inf"), -float("inf")])
def test_where_tst(device, dtype, h, w, scalar):
    if dtype == torch.bfloat16 and isnan(scalar):
        pytest.xfail("NaN is packed as inf for ttnn.bfloat16")

    torch.manual_seed(0)

    ttnn_dtype = ttnn.bfloat16
    if dtype == torch.float32:
        ttnn_dtype = ttnn.float32

    C = torch.rand((h, w), dtype=dtype).uniform_(-100, 100)
    T = scalar
    F = torch.rand((h, w), dtype=dtype).uniform_(-100, 100)

    C = (C > 0).float()
    ttnn_C = ttnn.from_torch(C, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_F = ttnn.from_torch(F, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    golden = torch.where(C.bool(), T, F)
    ttnn_result = ttnn.where(ttnn_C, T, ttnn_F)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("h, w", [[64, 128]])
@pytest.mark.parametrize(
    "scalar1, scalar2",
    [
        [15.5, 31.25],
        [15.5, float("nan")],
        [float("nan"), 31.25],
        [float("inf"), -float("inf")],
        [-float("inf"), float("nan")],
    ],
)
def test_where_tss(device, dtype, h, w, scalar1, scalar2):
    if dtype == torch.bfloat16 and (isnan(scalar1) or isnan(scalar2)):
        pytest.xfail("NaN is packed as inf for ttnn.bfloat16")

    torch.manual_seed(0)

    ttnn_dtype = ttnn.bfloat16
    if dtype == torch.float32:
        ttnn_dtype = ttnn.float32

    C = torch.rand((h, w), dtype=dtype).uniform_(-100, 100)
    T = scalar1
    F = scalar2

    C = (C > 0).float()
    ttnn_C = ttnn.from_torch(C, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    golden = torch.where(C.bool(), T, F)
    ttnn_result = ttnn.where(ttnn_C, T, F)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.float32, ttnn.float32),
        (torch.bfloat16, ttnn.bfloat16),
    ],
)
@pytest.mark.parametrize(
    "scalars",
    [
        (1000.0, 700.0),
        (float("inf"), 1.0),
        (1.0, float("inf")),
        (float("nan"), 0.0),
        (2.0, float("nan")),
        (-0.0, 34.5),
    ],
)
@pytest.mark.parametrize(
    "input_shapes",
    [
        torch.Size([64, 128]),
        torch.Size([3, 128, 32]),
    ],
)
def test_where_TSS_float_types(torch_dtype, ttnn_dtype, scalars, input_shapes, device):
    condition = torch.tensor([[0, 1] * (input_shapes[-1] // 2)] * input_shapes[0], dtype=torch_dtype)
    scalar_true, scalar_false = scalars

    torch_result = torch.where(condition.bool(), scalar_true, scalar_false)
    if torch_dtype != torch.float32:
        torch_result = torch.where(
            torch.isnan(torch_result), torch.tensor(float("inf"), dtype=torch_dtype), torch_result
        )

    ttnn_condition = ttnn.from_torch(condition, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_condition, scalar_true, scalar_false)

    tt_result = ttnn.to_torch(ttnn_result)
    assert torch_equal_nan(tt_result, torch_result)


@pytest.mark.parametrize(
    "scalars",
    [
        (3, 7),
        (-10, 42),
        (0, 1),
        (9999, -9999),
        (-24567, 16777216),
        (-16777216, 56789),
        (-2147483647, 2147483647),
    ],
)
@pytest.mark.parametrize(
    "input_shapes",
    [
        torch.Size([3, 128, 32]),
        torch.Size([1, 3, 320, 384]),
    ],
)
def test_where_TSS_int_types(scalars, input_shapes, device):
    scalar_true, scalar_false = scalars
    condition = torch.tensor([[0, 1] * (input_shapes[-1] // 2)] * input_shapes[0], dtype=torch.int32)

    torch_result = torch.where(condition.bool(), scalar_true, scalar_false)

    ttnn_condition = ttnn.from_torch(condition, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_condition, scalar_true, scalar_false)

    tt_result = ttnn.to_torch(ttnn_result)

    assert torch.equal(tt_result, torch_result)


@pytest.mark.parametrize(
    "scalars",
    [
        (3, 7),
        (10, 42),
        (0, 1),
        (24567, 16777216),
        (16777216, 56789),
        (2147483647, 3294967295),
        (4274947110, 3264965225),
        (3294967295, 4294967295),
    ],
)
@pytest.mark.parametrize(
    "input_shapes",
    [
        torch.Size([64, 128]),
    ],
)
def test_where_TSS_uint32_types(scalars, input_shapes, device):
    scalar_true, scalar_false = scalars
    condition = torch.tensor([[0, 1] * (input_shapes[-1] // 2)] * input_shapes[0], dtype=torch.uint32)

    torch_result = torch.where(condition.bool(), scalar_true, scalar_false)

    ttnn_condition = ttnn.from_torch(condition, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_condition, scalar_true, scalar_false)

    tt_result = ttnn.to_torch(ttnn_result, dtype=torch.uint32)
    torch_result = torch_result.to(torch.uint32)
    assert torch.equal(tt_result, torch_result)


def test_div_edgcase(device):
    a = torch.tensor([1, 2, -4, 0, -6, 0], dtype=torch.bfloat16)
    b = torch.tensor([-1, 0, 0, 0, -2, 7], dtype=torch.bfloat16)

    ttnn_a = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_b = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.div(ttnn_a, ttnn_b, fast_and_approximate_mode=False)
    golden_tensor = torch.div(a, b)

    output_tensor = ttnn.to_torch(output_tensor)

    # fast_and_approximate_mode=False (accurate mode)
    # output_tensor tensor([-1., inf, -inf, inf,  3.,  0.], dtype=torch.bfloat16)
    # golden_tensor tensor([-1., inf, -inf, nan,  3.,  0.], dtype=torch.bfloat16)

    # Replace NaN values in golden tensor with inf to match expected behavior of ttnn.bfloat16
    golden_tensor = torch.where(
        torch.isnan(golden_tensor), torch.tensor(float("inf"), dtype=golden_tensor.dtype), golden_tensor
    )

    assert torch.allclose(output_tensor, golden_tensor, equal_nan=False)


def test_addcdiv_edgcase(device):
    # Hardcoded input tensors
    a = torch.tensor([1, 2, -4, 0, -6, 0], dtype=torch.bfloat16)
    b = torch.tensor([-1, 0, 0, 0, -2, 7], dtype=torch.bfloat16)
    c = torch.tensor([0, 0, 0, 0, 0, 0], dtype=torch.bfloat16)

    ttnn_a = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_b = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_c = ttnn.from_torch(c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    value = -0.5
    output_tensor = ttnn.addcdiv(ttnn_c, ttnn_a, ttnn_b, value=value)
    golden_tensor = torch.addcdiv(c, a, b, value=value)

    output_tensor = ttnn.to_torch(output_tensor)
    # output_tensor tensor([ 0.5000,    -inf,     inf,     inf, -1.5000,  0.0000],dtype=torch.bfloat16)
    # golden_tensor tensor([ 0.5000,    -inf,     inf,     nan, -1.5000,  0.0000],dtype=torch.bfloat16)

    # Where golden is NaN (e.g. 0/0), normalize ttnn output to NaN for comparison
    output_tensor = torch.where(
        torch.isnan(golden_tensor),
        torch.tensor(float("nan"), dtype=output_tensor.dtype, device=output_tensor.device),
        output_tensor,
    )
    assert torch.allclose(output_tensor, golden_tensor, equal_nan=True)


def test_addcdiv_edgcase_fp32(device):
    a = torch.tensor([1, 2, -4, 0, -6, 0], dtype=torch.float32)
    b = torch.tensor([-1, 0, 0, 0, -2, 7], dtype=torch.float32)
    c = torch.tensor([0, 0, 0, 0, 0, 0], dtype=torch.float32)

    ttnn_a = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_b = ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_c = ttnn.from_torch(c, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.addcdiv(ttnn_c, ttnn_a, ttnn_b, value=-0.5)
    golden_tensor = torch.addcdiv(c, a, b, value=-0.5)

    output_tensor1 = ttnn.to_torch(output_tensor)

    # output_tensor tensor([ 0.5000,    -inf,     inf,     nan, -1.5000,  0.0000])
    # golden_tensor tensor([ 0.5000,    -inf,     inf,     nan, -1.5000,  0.0000])

    assert torch_equal_nan(output_tensor1, golden_tensor)


@pytest.mark.parametrize(
    "a_shape, b_shape, c_shape", [((1, 4, 1), (1, 1, 768), (1, 4, 768)), ((1, 4, 768), (1, 4, 768), (1, 4, 768))]
)
def test_ttnn_where_forge_nan(device, a_shape, b_shape, c_shape):
    C = torch.ones(a_shape, dtype=torch.float32)
    T = torch.randn(b_shape, dtype=torch.float32)
    F = torch.ones(c_shape, dtype=torch.float32) * float("nan")
    golden = torch.where(C != 0, T, F)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_F = ttnn.from_torch(F, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


# Issue: #27153
@pytest.mark.parametrize(
    "c_shape, t_shape, f_shape",
    [
        [(1, 256, 6, 6), (1,), (1,)],
        [(1, 256, 6, 6), (1, 256, 6, 6), (1,)],
        [(1, 512, 14, 14), (1,), (1,)],
        [(1, 512, 14, 14), (1, 512, 14, 14), (1,)],
    ],
)
def test_where_int_golden_verification(c_shape, t_shape, f_shape, device):
    torch.manual_seed(42)

    # Generate random input tensors
    condition_torch = torch.randint(0, 100, c_shape)

    # True values tensor: Random float values
    true_vals_torch = torch.randn(t_shape, dtype=torch.float32) * 10

    # False values tensor: Random float values (different range for distinction)
    false_vals_torch = torch.randn(f_shape, dtype=torch.float32) * 5 + 100

    # Compute golden reference using PyTorch
    golden_output = torch.where(condition_torch.bool(), true_vals_torch, false_vals_torch)

    # Convert to ttnn tensors
    condition_ttnn = ttnn.from_torch(condition_torch, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    true_vals_ttnn = ttnn.from_torch(true_vals_torch, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    false_vals_ttnn = ttnn.from_torch(false_vals_torch, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    result_ttnn = ttnn.where(condition_ttnn, true_vals_ttnn, false_vals_ttnn)
    result_torch = ttnn.to_torch(result_ttnn)

    assert torch_equal_nan(
        result_torch, golden_output
    ), f"Values don't match. Max difference: {torch.max(torch.abs(result_torch - golden_output))}"


@pytest.mark.parametrize(
    "a_shape, b_shape, c_shape",
    [
        ((2, 2, 128, 128), (1, 1, 1, 128), (1, 1, 1, 128)),  # row bcast
        ((2, 2, 128, 128), (1, 1, 128, 1), (1, 1, 128, 1)),  # col bcast
        ((128, 128), (2, 2, 2, 128, 128), (2, 2, 128, 128)),  # outer
        ((128, 128), (128, 128), (128, 128)),
        ((4, 1, 1, 1, 1, 1), (4, 2, 2, 2, 128, 128), (4, 1, 2, 1, 128, 128)),  # scalar bcast
        ((3, 2, 3, 64, 128), (3, 2, 3, 1, 1), (3, 2, 3, 1, 1)),  # scalar
    ],
)
@pytest.mark.parametrize("scalar", [15.5])
@pytest.mark.parametrize("variant", ["TTT", "TST", "TTS"])
@pytest.mark.parametrize("condition", [1, 0])
def test_ttnn_where_preallocated(a_shape, b_shape, c_shape, scalar, variant, condition, device):
    torch.manual_seed(0)

    C = torch.ones(a_shape, dtype=torch.float32) * condition
    # Set zeros at flattened indices which are multiples of 8
    C_flat = C.flatten()
    C_flat[::8] = 1 - condition
    C = C_flat.reshape(a_shape)

    if variant == "TTS":
        T = torch.randn(b_shape, dtype=torch.float32)
        F = scalar

    elif variant == "TST":
        T = scalar
        F = torch.randn(b_shape, dtype=torch.float32)

    elif variant == "TTT":
        T = torch.randn(b_shape, dtype=torch.float32)
        F = torch.ones(c_shape, dtype=torch.float32) * 10
    elif variant == "TSS":
        T = scalar
        F = 25.5

    golden = torch.where(C.bool(), T, F)
    out = torch.zeros_like(golden)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_out = ttnn.from_torch(out, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    if variant == "TTS":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = scalar
    elif variant == "TST":
        ttnn_T = scalar
        ttnn_F = ttnn.from_torch(F, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    elif variant == "TTT":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = ttnn.from_torch(F, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    elif variant == "TSS":
        ttnn_T = scalar
        ttnn_F = 25.5

    ttnn.where(ttnn_C, ttnn_T, ttnn_F, output_tensor=ttnn_out)
    result = ttnn.to_torch(ttnn_out)
    assert torch_equal_nan(result, golden)


@pytest.mark.parametrize(
    "shape, sub_core_grid",
    [
        (
            (torch.Size([1, 2, 32, 960])),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
                ]
            ),
        ),
        (
            (torch.Size([1, 7, 32, 96])),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 6)),
                ]
            ),
        ),
        (
            (torch.Size([1, 8, 32, 128])),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 6)),
                ]
            ),
        ),
        (
            (torch.Size([1, 17, 32, 32])),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 6)),
                ]
            ),
        ),
        (
            (torch.Size([1, 1, 32, 128 * 1024])),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
                ]
            ),
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scalar", [15.5])
@pytest.mark.parametrize("variant", ["TTS", "TST", "TTT"])
# make_condition_tensor mixes both predicate values, so either setting exercises both branches.
@pytest.mark.parametrize("condition", [1])
def test_where_subcore_grid(device, shape, sub_core_grid, dtype, scalar, variant, condition):
    torch.manual_seed(0)
    tor_dtype = dtype

    ttnn_dtype = ttnn.bfloat16
    if dtype == torch.float32:
        ttnn_dtype = ttnn.float32

    C = make_condition_tensor(shape, tor_dtype, condition)

    if variant == "TTS":
        T = torch.randn(shape, dtype=tor_dtype)
        F = scalar
    elif variant == "TST":
        T = scalar
        F = torch.randn(shape, dtype=tor_dtype)
    elif variant == "TTT":
        T = torch.randn(shape, dtype=tor_dtype)
        F = torch.ones(shape, dtype=tor_dtype) * 10
    golden = torch.where(C.bool(), T, F)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if variant == "TTS":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = scalar
    elif variant == "TST":
        ttnn_T = scalar
        ttnn_F = ttnn.from_torch(F, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    elif variant == "TTT":
        ttnn_T = ttnn.from_torch(T, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn_F = ttnn.from_torch(F, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F, sub_core_grids=sub_core_grid)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


@pytest.mark.parametrize(
    "shape, sub_core_grid",
    [
        (
            torch.Size([1, 2, 32, 960]),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
                ]
            ),
        ),
        (
            torch.Size([1, 7, 32, 96]),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 6)),
                ]
            ),
        ),
        (
            torch.Size([1, 1, 32, 128]),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1)),
                ]
            ),
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "scalar_true, scalar_false",
    [
        (15.5, 31.25),
        (0.0, -11.3125),
    ],
)
@pytest.mark.parametrize("condition", [1, 0])
def test_where_tss_subcore_grid(device, shape, sub_core_grid, dtype, scalar_true, scalar_false, condition):
    torch.manual_seed(0)

    ttnn_dtype = ttnn.bfloat16 if dtype == torch.bfloat16 else ttnn.float32

    C = make_condition_tensor(shape, dtype, condition)

    golden = torch.where(C.bool(), scalar_true, scalar_false)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_result = ttnn.where(ttnn_C, scalar_true, scalar_false, sub_core_grids=sub_core_grid)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


# Tests for INT32/UINT32 predicate with sub_core_grids — exercises the typecast path
# (INT32/UINT32 predicate is internally typecast to float before the where kernel runs).


@pytest.mark.parametrize(
    "shape, sub_core_grid",
    [
        (
            torch.Size([1, 2, 32, 960]),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
                ]
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "scalar_true, scalar_false",
    [
        (0.0, -11.33),
    ],
)
@pytest.mark.parametrize("condition", [1])
def test_where_tss_int32_predicate_sub_core_grid(device, shape, sub_core_grid, scalar_true, scalar_false, condition):
    """TSS variant: INT32 predicate, float scalars, sub_core_grids.

    Exercises the internal typecast path where the INT32 predicate is cast to
    float before the ternary where kernel, with a sub_core_grid restriction.
    """
    torch.manual_seed(0)

    C = make_condition_tensor(shape, torch.int32, condition)
    golden = torch.where(C.bool(), scalar_true, scalar_false)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_result = ttnn.where(ttnn_C, scalar_true, scalar_false, sub_core_grids=sub_core_grid)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


@pytest.mark.parametrize(
    "shape, sub_core_grid",
    [
        (
            torch.Size([1, 2, 32, 960]),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
                ]
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "scalar_true, scalar_false",
    [
        (0.0, -11.33),
    ],
)
@pytest.mark.parametrize("condition", [1])
def test_where_tss_uint32_predicate_sub_core_grid(device, shape, sub_core_grid, scalar_true, scalar_false, condition):
    """TSS variant: UINT32 predicate, float scalars, sub_core_grids.

    Exercises the internal typecast path where the UINT32 predicate is cast to
    float before the ternary where kernel, with a sub_core_grid restriction.
    """
    torch.manual_seed(0)

    C = make_condition_tensor(shape, torch.int32, condition).abs()
    golden = torch.where(C.bool(), scalar_true, scalar_false)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_result = ttnn.where(ttnn_C, scalar_true, scalar_false, sub_core_grids=sub_core_grid)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


@pytest.mark.parametrize(
    "shape, sub_core_grid",
    [
        (
            torch.Size([1, 2, 32, 960]),
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
                ]
            ),
        ),
    ],
)
@pytest.mark.parametrize("condition", [1])
def test_where_ttt_int32_predicate_sub_core_grid(device, shape, sub_core_grid, condition):
    """TTT variant: INT32 predicate, float tensors, sub_core_grids.

    Exercises the internal typecast path where the INT32 predicate is cast to
    float before the ternary where kernel in the tensor-tensor-tensor variant,
    with a sub_core_grid restriction.
    """
    torch.manual_seed(0)

    C = make_condition_tensor(shape, torch.int32, condition)
    T = torch.randn(shape, dtype=torch.float32)
    F = torch.ones(shape, dtype=torch.float32) * 10.0
    golden = torch.where(C.bool(), T, F)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_F = ttnn.from_torch(F, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F, sub_core_grids=sub_core_grid)
    result = ttnn.to_torch(ttnn_result)

    assert torch_equal_nan(result, golden)


# Program cache bug tests - ensure different broadcast configurations don't collide
# Issue 43368: When padded shapes are identical but logical shapes differ (e.g., [1,1,32] vs [1,8,1]),
# the program cache key must distinguish them to avoid using wrong kernel configuration.


@pytest.mark.parametrize("variant", ["TTT", "TTS", "TST"])
def test_where_program_cache_different_broadcast_shapes(device, variant):
    """
    Test that sequential where ops with same broadcast_type but different
    per-operand broadcast configurations don't collide in program cache.
    """
    torch.manual_seed(42)

    # First where: predicate broadcasts on rows (1x32 -> 4x32)
    pred1 = torch.zeros(1, 1, 32, dtype=torch.bfloat16)
    pred1[:, :, 16:] = 1.0

    # Second where: predicate broadcasts on columns (8x1 -> 8x32)
    pred2 = torch.zeros(1, 8, 1, dtype=torch.bfloat16)
    pred2[:, 4:, :] = 1.0

    if variant == "TTT":
        true1 = torch.randn(1, 1, 1, dtype=torch.bfloat16)
        false1 = torch.randn(1, 4, 32, dtype=torch.bfloat16)
        true2 = torch.randn(1, 1, 1, dtype=torch.bfloat16)
        false2 = torch.randn(1, 8, 32, dtype=torch.bfloat16)

        expected1 = torch.where(pred1.bool().expand_as(false1), true1.expand_as(false1), false1)
        expected2 = torch.where(pred2.bool().expand_as(false2), true2.expand_as(false2), false2)

        pred1_ttnn = ttnn.from_torch(pred1, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        true1_ttnn = ttnn.from_torch(true1, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        false1_ttnn = ttnn.from_torch(false1, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        result1 = ttnn.to_torch(ttnn.where(pred1_ttnn, true1_ttnn, false1_ttnn))

        pred2_ttnn = ttnn.from_torch(pred2, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        true2_ttnn = ttnn.from_torch(true2, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        false2_ttnn = ttnn.from_torch(false2, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        result2 = ttnn.to_torch(ttnn.where(pred2_ttnn, true2_ttnn, false2_ttnn))

    elif variant == "TTS":
        true1 = torch.randn(1, 4, 32, dtype=torch.bfloat16)
        true2 = torch.randn(1, 8, 32, dtype=torch.bfloat16)
        scalar_false = 0.0

        expected1 = torch.where(pred1.bool().expand_as(true1), true1, torch.full_like(true1, scalar_false))
        expected2 = torch.where(pred2.bool().expand_as(true2), true2, torch.full_like(true2, scalar_false))

        pred1_ttnn = ttnn.from_torch(pred1, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        true1_ttnn = ttnn.from_torch(true1, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        result1 = ttnn.to_torch(ttnn.where(pred1_ttnn, true1_ttnn, scalar_false))

        pred2_ttnn = ttnn.from_torch(pred2, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        true2_ttnn = ttnn.from_torch(true2, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        result2 = ttnn.to_torch(ttnn.where(pred2_ttnn, true2_ttnn, scalar_false))

    elif variant == "TST":
        false1 = torch.randn(1, 4, 32, dtype=torch.bfloat16)
        false2 = torch.randn(1, 8, 32, dtype=torch.bfloat16)
        scalar_true = 1.0

        expected1 = torch.where(pred1.bool().expand_as(false1), torch.full_like(false1, scalar_true), false1)
        expected2 = torch.where(pred2.bool().expand_as(false2), torch.full_like(false2, scalar_true), false2)

        pred1_ttnn = ttnn.from_torch(pred1, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        false1_ttnn = ttnn.from_torch(false1, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        result1 = ttnn.to_torch(ttnn.where(pred1_ttnn, scalar_true, false1_ttnn))

        pred2_ttnn = ttnn.from_torch(pred2, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        false2_ttnn = ttnn.from_torch(false2, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        result2 = ttnn.to_torch(ttnn.where(pred2_ttnn, scalar_true, false2_ttnn))

    assert_equal(expected1, result1)
    assert_equal(expected2, result2)


# The preallocated-output shape check compared the output's shape with itself, so a smaller output
# silently got a partial result and a larger one made the reader run past the inputs.
@pytest.mark.parametrize(
    "input_shape, output_shape",
    [((1, 1, 64, 64), (1, 1, 32, 32)), ((1, 1, 32, 32), (1, 1, 64, 64))],
    ids=["output_smaller", "output_larger"],
)
def test_where_rejects_mismatched_preallocated_output(device, expect_error, input_shape, output_shape):
    def to_device(t):
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    cond = to_device(torch.randint(0, 2, input_shape).bfloat16())
    true_values = to_device(torch.randn(input_shape).bfloat16())
    false_values = to_device(torch.randn(input_shape).bfloat16())
    out = to_device(torch.zeros(output_shape).bfloat16())
    with expect_error(RuntimeError, "requires its shape to match the computed shape"):
        ttnn.where(cond, true_values, false_values, output_tensor=out)


# The row-major binary_ng readers built B's tensor accessor at common-runtime-arg offset 0, so with both
# operands sharded B's pages were decoded with A's shape and read from the wrong cores.
def test_where_scalar_row_major_both_sharded_broadcast(device):
    grid = device.compute_with_storage_grid_size()
    if grid.x < 8:
        pytest.skip("needs 8 cores in a row")
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})

    def height_sharded(t):
        rows = t.shape[0] * t.shape[1] * t.shape[2]
        mem_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core_grid, (rows // 8, t.shape[3]), ttnn.ShardOrientation.ROW_MAJOR),
        )
        return ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config
        )

    torch.manual_seed(0)
    torch_pred = torch.randint(0, 2, (1, 1, 256, 64)).bfloat16()
    torch_true = torch.randn((1, 4, 256, 64)).bfloat16()

    out = ttnn.where(height_sharded(torch_pred), height_sharded(torch_true), 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    expected = torch.where(torch_pred.bool(), torch_true, torch.zeros_like(torch_true))
    assert torch.equal(ttnn.to_torch(out), expected)


@pytest.mark.parametrize("ttnn_dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bfp8", "bfp4"])
@pytest.mark.parametrize(
    "c_shape, t_shape, f_shape, condition",
    [
        ((1, 1, 64, 1), (1, 1, 64, 64), (1, 1, 64, 64), None),  # predicate column broadcast
        ((1, 1, 64, 64), (1, 1, 1, 64), (1, 1, 64, 64), 1),  # true-value row broadcast
        ((1, 1, 64, 64), (1, 1, 64, 64), (1, 1, 1, 1), 0),  # false-value scalar broadcast
    ],
    ids=["col_bcast_predicate", "row_bcast_true", "scalar_bcast_false"],
)
def test_where_block_float_subtile_broadcast(device, ttnn_dtype, c_shape, t_shape, f_shape, condition):
    """The broadcast tile is filled by the reader, which must use the block-float layout of its CB."""
    torch.manual_seed(0)
    if condition is None:
        torch_c = torch.randint(0, 2, c_shape).bfloat16()
    else:
        torch_c = torch.full(c_shape, float(condition), dtype=torch.bfloat16)

    def round_trip(t):
        tt = ttnn.from_torch(t, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
        return tt, ttnn.to_torch(tt)

    tt_c, torch_c = round_trip(torch_c)
    tt_t, torch_t = round_trip(torch.randn(t_shape).bfloat16())
    tt_f, torch_f = round_trip(torch.randn(f_shape).bfloat16())

    result = ttnn.to_torch(ttnn.where(tt_c, tt_t, tt_f))
    # Every 16-element block of the output comes from a single operand, so block-float rounding is exact.
    assert torch.equal(result, torch.where(torch_c.bool(), torch_t, torch_f))


@pytest.mark.parametrize(
    "predicate_dtype, value_dtype",
    [(ttnn.float32, ttnn.bfloat16), (ttnn.bfloat16, ttnn.float32)],
    ids=["float32_predicate", "float32_values"],
)
@pytest.mark.parametrize(
    "c_shape, f_shape",
    [((1, 1, 64, 64), (1, 1, 64, 64)), ((1, 1, 64, 1), (1, 1, 64, 64)), ((1, 1, 64, 64), (1, 1, 1, 1))],
    ids=["no_bcast", "col_bcast_predicate", "scalar_bcast_false"],
)
def test_where_mixed_float32_bfloat16_operands(device, predicate_dtype, value_dtype, c_shape, f_shape):
    """Any float32 operand needs a 32-bit Dest, and each operand must be unpacked with its own format."""
    torch.manual_seed(0)
    t_shape = (1, 1, 64, 64)

    def round_trip(torch_tensor, dtype):
        tt_tensor = ttnn.from_torch(torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        return tt_tensor, ttnn.to_torch(tt_tensor)

    tt_c, torch_c = round_trip(torch.randint(0, 2, c_shape).float(), predicate_dtype)
    tt_t, torch_t = round_trip(torch.randn(t_shape), value_dtype)
    tt_f, torch_f = round_trip(torch.randn(f_shape), value_dtype)

    result = ttnn.to_torch(ttnn.where(tt_c, tt_t, tt_f))
    assert torch.equal(result, torch.where(torch_c.bool(), torch_t, torch_f))


@pytest.mark.parametrize(
    "ttnn_dtype, scalar",
    [
        (ttnn.int32, 2.5),
        (ttnn.int32, float("inf")),
        (ttnn.int32, 2.0**31),
        (ttnn.uint32, -1.0),
        (ttnn.uint32, 0.5),
        (ttnn.uint32, float("nan")),
    ],
)
@pytest.mark.parametrize("variant", ["TTS", "TST"])
def test_where_rejects_scalar_not_representable_in_int_tensor(device, expect_error, ttnn_dtype, scalar, variant):
    """The scalar is packed with the integer tensor's dtype, which would silently truncate or wrap it."""
    shape = (1, 1, 32, 32)
    tt_c = ttnn.from_torch(
        torch.ones(shape, dtype=torch.int32), dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    tt_t = ttnn.from_torch(
        torch.ones(shape, dtype=torch.int32), dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "cannot represent the scalar"):
        if variant == "TTS":
            ttnn.where(tt_c, tt_t, scalar)
        else:
            ttnn.where(tt_c, scalar, tt_t)


@pytest.mark.parametrize("variant", ["TTS", "TST"])
@pytest.mark.parametrize("int8_tensor", ["predicate", "value", "output"])
def test_where_rejects_int8_with_scalar_branch(device, expect_error, variant, int8_tensor):
    data = torch.ones((1, 1, 32, 32), dtype=torch.int32)
    int8 = ttnn.from_torch(data.to(torch.int8), dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device)
    int32 = ttnn.from_torch(data, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    predicate = int8 if int8_tensor == "predicate" else int32
    value = int8 if int8_tensor == "value" else int32
    output = int8 if int8_tensor == "output" else None
    true_value, false_value = (value, 1.0) if variant == "TTS" else (1.0, value)

    role = "output" if output is not None else "input"
    with expect_error(RuntimeError, rf"WHERE does not support .* {role}\. Supported {role} dtypes"):
        ttnn.where(predicate, true_value, false_value, output_tensor=output)


@pytest.mark.parametrize(
    "c_shape, t_shape, f_shape",
    [
        ((1, 1, 32, 64), (1, 1, 32, 64), (1, 1, 32, 64)),  # one tile row, two tile columns
        ((2, 3, 64, 128), (2, 3, 64, 128), (2, 3, 64, 128)),  # multi-batch, tile-aligned
        ((3, 2, 3, 64, 128), (3, 2, 3, 64, 128), (3, 2, 3, 64, 128)),  # 5D tensor
        ((256,), (256,), (256,)),  # 1D flat
    ],
)
@pytest.mark.parametrize("condition", [1, 0])
def test_ttnn_where_uint8_ttt(c_shape, t_shape, f_shape, condition, device):
    # The ternary where LLK has no UInt8 SFPU variant. This previously selected the
    # Float16_b variant while Dest stayed 16-bit, and every output element came back 0.
    torch.manual_seed(0)
    C = torch.ones(c_shape, dtype=torch.uint8) * condition
    # Exercise the low end (0) as well as the top of the range, since the predicate value 0
    # collides with the false-branch value 0.
    T = torch.randint(1, 50, t_shape, dtype=torch.uint8)
    F = torch.randint(200, 250, f_shape, dtype=torch.uint8)
    golden = torch.where(C.bool(), T, F)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_F = ttnn.from_torch(F, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F)

    assert ttnn_result.dtype == ttnn.uint8
    result = ttnn.to_torch(ttnn_result)
    assert torch.equal(result, golden), f"expected {golden.flatten()[:8].tolist()}, got {result.flatten()[:8].tolist()}"


@pytest.mark.parametrize(
    "torch_dtype, ttnn_dtype",
    [
        (torch.int32, ttnn.uint16),
        (torch.int64, ttnn.uint8),  # uint8 reference, compared against the uint16 control below
    ],
)
@pytest.mark.parametrize(
    "c_shape, t_shape, f_shape",
    [
        ((1, 1, 32, 64), (1, 1, 32, 64), (1, 1, 32, 64)),
        ((2, 3, 64, 128), (2, 3, 64, 128), (2, 3, 64, 128)),
    ],
)
@pytest.mark.parametrize("condition", [1, 0])
def test_ttnn_where_uint16_control(c_shape, t_shape, f_shape, condition, torch_dtype, ttnn_dtype, device):
    # Controls for the UINT8 TTT case. UINT16 is the 16-bit format the LLK genuinely supports,
    # and INT32 is the 32-bit format; both must stay exact.
    torch.manual_seed(0)
    C = torch.ones(c_shape, dtype=torch.int32) * condition
    hi = 255 if ttnn_dtype == ttnn.uint8 else 60000
    T = torch.randint(1, hi, t_shape, dtype=torch.int64).to(torch_dtype)
    F = torch.randint(0, hi, f_shape, dtype=torch.int64).to(torch_dtype)
    golden = torch.where(C.bool(), T, F)

    ttnn_C = ttnn.from_torch(C, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_F = ttnn.from_torch(F, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F)

    result = ttnn.to_torch(ttnn_result).to(torch_dtype)
    assert torch.equal(result, golden), f"expected {golden.flatten()[:8].tolist()}, got {result.flatten()[:8].tolist()}"


def _every_value_where_inputs(torch_dtype, lo, hi, pred_dtype):
    # Shape [1, 1, 64, 128] = 8192 elements. The value operands cycle through every value of the
    # dtype (including -128 for int8) in both the true and the false branch, and the predicate mixes
    # zero and non-zero (including the dtype's extremes) so each value is selected and rejected.
    n = 64 * 128
    span = hi - lo + 1
    idx = torch.arange(n, dtype=torch.int64)
    T = (lo + idx % span).to(torch_dtype).reshape(1, 1, 64, 128)
    F = (hi - (idx * 5 + 3) % span).to(torch_dtype).reshape(1, 1, 64, 128)
    pred_values = torch.tensor([0, 1, 0, 7, 0, 1, 1, 0, 3], dtype=torch.int64)
    C = pred_values[idx % pred_values.numel()].to(pred_dtype).reshape(1, 1, 64, 128)
    return C, T, F


@pytest.mark.parametrize(
    "pred_ttnn_dtype, pred_torch_dtype, value_ttnn_dtype, value_torch_dtype, lo, hi",
    [
        (ttnn.int8, torch.int8, ttnn.int8, torch.int8, -127, 127),  # int8 predicate, int8 values
        (ttnn.int32, torch.int32, ttnn.int8, torch.int8, -127, 127),  # int32 predicate, int8 values
        (ttnn.uint8, torch.uint8, ttnn.uint8, torch.uint8, 0, 255),  # control, uint8 predicate and values
        (ttnn.int32, torch.int32, ttnn.uint8, torch.uint8, 0, 255),  # control, int32 predicate, uint8 values
        (ttnn.int32, torch.int32, ttnn.int32, torch.int32, -128, 127),  # control, int32 everywhere
    ],
    ids=[
        "int8_pred_int8_values",
        "int32_pred_int8_values",
        "uint8_pred_uint8_values",
        "int32_pred_uint8_values",
        "int32_pred_int32_values",
    ],
)
def test_ttnn_where_8bit_every_value(
    pred_ttnn_dtype, pred_torch_dtype, value_ttnn_dtype, value_torch_dtype, lo, hi, device
):
    # An int8 operand used to be read through the 16-bit Dest path, so every value came back wrong when
    # all operands were int8. -128 is left out: the unpacker reads int8 as sign-magnitude, which has no -128.
    C, T, F = _every_value_where_inputs(value_torch_dtype, lo, hi, pred_torch_dtype)
    golden = torch.where(C != 0, T, F)

    ttnn_C = ttnn.from_torch(C, dtype=pred_ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_T = ttnn.from_torch(T, dtype=value_ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_F = ttnn.from_torch(F, dtype=value_ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_result = ttnn.where(ttnn_C, ttnn_T, ttnn_F)

    assert ttnn_result.dtype == value_ttnn_dtype
    result = ttnn.to_torch(ttnn_result).to(value_torch_dtype)
    bad = (result != golden).flatten().nonzero().flatten()
    assert bad.numel() == 0, (
        f"{bad.numel()} of {golden.numel()} wrong, first want {golden.flatten()[bad[:8]].tolist()}, "
        f"got {result.flatten()[bad[:8]].tolist()}"
    )


@pytest.mark.parametrize("bcast_operand", [0, 1, 2], ids=["predicate", "true", "false"])
@pytest.mark.parametrize("bcast_hw", [(1, 1), (64, 1), (1, 64)], ids=["scalar", "col", "row"])
@pytest.mark.parametrize("ttnn_dtype, torch_dtype", [(ttnn.uint8, torch.uint8), (ttnn.int8, torch.int8)])
def test_where_8bit_subtile_broadcast(device, ttnn_dtype, torch_dtype, bcast_hw, bcast_operand):
    """The reader fills the broadcast tile and must store one byte per element."""
    torch.manual_seed(0)
    shapes = [(2, 1, 64, 64)] * 3
    shapes[bcast_operand] = (2, 1, *bcast_hw)
    operands = [torch.randint(0, 2, shapes[0]), *(torch.randint(1, 100, shape) for shape in shapes[1:])]
    operands = [operand.to(torch_dtype) for operand in operands]
    golden = torch.where(operands[0] != 0, operands[1], operands[2])

    result = ttnn.where(
        *(ttnn.from_torch(t, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device) for t in operands)
    )

    assert torch.equal(ttnn.to_torch(result).to(torch_dtype), golden)


@pytest.mark.parametrize("variant", ["TTS", "TST"])
@pytest.mark.parametrize(
    "condition_layout, tensor_layout",
    [(ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT), (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)],
)
@pytest.mark.parametrize(
    "condition_shape, tensor_shape",
    [((1, 2, 64, 128), (1, 2, 64, 128)), ((1, 2, 50, 70), (1, 2, 50, 70)), ((1, 1, 64, 128), (1, 2, 64, 128))],
)
def test_where_scalar_mixed_layouts(device, variant, condition_layout, tensor_layout, condition_shape, tensor_shape):
    """A row-major condition with a tiled tensor, or the reverse, selects the same elements as torch."""
    torch.manual_seed(0)
    condition = (torch.randn(condition_shape) > 0).to(torch.bfloat16)
    values = torch.randn(tensor_shape, dtype=torch.bfloat16)
    tt_c = ttnn.from_torch(condition, dtype=ttnn.bfloat16, layout=condition_layout, device=device)
    tt_v = ttnn.from_torch(values, dtype=ttnn.bfloat16, layout=tensor_layout, device=device)
    if variant == "TTS":
        expected = torch.where(condition.bool(), values, 2.0)
        result = ttnn.where(tt_c, tt_v, 2.0)
    else:
        expected = torch.where(condition.bool(), 2.0, values)
        result = ttnn.where(tt_c, 2.0, tt_v)
    assert torch.equal(ttnn.to_torch(result).reshape(expected.shape), expected)
