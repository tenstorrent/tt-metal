# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import ml_dtypes
import numpy as np
import pytest
import torch
import os
import sys

import ttnn
import ttml  # noqa: E402 h

from tests.ttnn.utils_for_testing import assert_with_ulp


def supported_autograd_types_except(*except_types):
    return tuple(
        data_type
        for data_type in ttnn.DataType.__members__.values()
        if data_type
        not in (
            ttnn.DataType.INVALID,
            ttnn.DataType.BFLOAT8_B,
            ttnn.DataType.BFLOAT4_B,
            ttnn.DataType.UINT8,
            ttnn.DataType.UINT16,
            ttnn.DataType.INT8,
            ttnn.DataType.FP8_E4M3,  # skipping FP8_E4M3 for now, until it is fully supported in tt-metal
        )
        + ttnn.MX_DTYPES  # Quasar-only block formats, not supported by ttml autograd
        + tuple(except_type for except_type in except_types)
    )


def do_test_numpy_autograd_conversion(
    tensor_data,
    numpy_type,
    autograd_type,
    layout,
    expect_type_exception,
    expect_runtime_exception,
):
    numpy_tensor = np.array(tensor_data, dtype=numpy_type)
    type_error = False
    runtime_error = False
    autograd_tensor = None

    def handle_error(exception, expected, encountered):
        if (not expected) or encountered:
            raise exception
        return True

    if autograd_type:
        if layout:
            try:
                autograd_tensor = ttml.autograd.Tensor.from_numpy(numpy_tensor, layout=layout, new_type=autograd_type)
            except TypeError as e:
                type_error = handle_error(e, expect_type_exception, type_error)
            except RuntimeError as e:
                runtime_error = handle_error(e, expect_runtime_exception, runtime_error)
        else:
            try:
                autograd_tensor = ttml.autograd.Tensor.from_numpy(numpy_tensor, new_type=autograd_type)
            except TypeError as e:
                type_error = handle_error(e, expect_type_exception, type_error)
            except RuntimeError as e:
                runtime_error = handle_error(e, expect_runtime_exception, runtime_error)
    else:
        if layout:
            try:
                autograd_tensor = ttml.autograd.Tensor.from_numpy(numpy_tensor, layout=layout)
            except TypeError as e:
                type_error = handle_error(e, expect_type_exception, type_error)
            except RuntimeError as e:
                runtime_error = handle_error(e, expect_runtime_exception, runtime_error)
        else:
            try:
                autograd_tensor = ttml.autograd.Tensor.from_numpy(numpy_tensor)
            except TypeError as e:
                type_error = handle_error(e, expect_type_exception, type_error)
            except RuntimeError as e:
                runtime_error = handle_error(e, expect_runtime_exception, runtime_error)

    if autograd_tensor:
        try:
            assert (autograd_tensor.to_numpy() == numpy_tensor).all()
            assert (autograd_tensor.to_numpy(new_type=autograd_type) == numpy_tensor).all()
        except RuntimeError as e:
            runtime_error = handle_error(e, expect_runtime_exception, runtime_error)
        else:
            for new_type in supported_autograd_types_except(autograd_type):
                try:
                    assert (autograd_tensor.to_numpy(new_type=new_type) == numpy_tensor).all()
                except TypeError as e:
                    type_error = handle_error(e, expect_type_exception, type_error)
                except RuntimeError as e:
                    runtime_error = handle_error(e, expect_runtime_exception, runtime_error)
    # sanity check: the occurrence of an exception implies we were expecting it
    assert (not type_error) or (type_error and expect_type_exception)
    assert (not runtime_error) or (runtime_error and expect_runtime_exception)


default_tensor_data = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
numpy_data_types = [np.float32, np.int32, np.uint32, ml_dtypes.bfloat16]
metal_data_types = [
    None,
    ttnn.DataType.BFLOAT16,
    ttnn.DataType.BFLOAT4_B,
    ttnn.DataType.BFLOAT8_B,
    ttnn.DataType.FLOAT32,
    ttnn.DataType.INT32,
    ttnn.DataType.UINT32,
]
layouts = [None, ttnn.Layout.ROW_MAJOR, ttnn.Layout.TILE]


"""cases which violate format conversion rules codified in C++ nanobind python bindings"""
unsupported_format_cases = [
    (default_tensor_data, ml_dtypes.bfloat16, ttnn.DataType.BFLOAT4_B, None),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.TILE,
    ),
    (default_tensor_data, ml_dtypes.bfloat16, ttnn.DataType.BFLOAT8_B, None),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.TILE,
    ),
    (default_tensor_data, ml_dtypes.bfloat16, ttnn.DataType.BFLOAT4_B, None),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.TILE,
    ),
    (default_tensor_data, ml_dtypes.bfloat16, ttnn.DataType.BFLOAT8_B, None),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.TILE,
    ),
    (default_tensor_data, np.float32, ttnn.DataType.BFLOAT4_B, None),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.TILE,
    ),
    (default_tensor_data, np.float32, ttnn.DataType.BFLOAT8_B, None),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.TILE,
    ),
    (default_tensor_data, np.float32, ttnn.DataType.BFLOAT4_B, None),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.TILE,
    ),
    (default_tensor_data, np.float32, ttnn.DataType.BFLOAT8_B, None),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.TILE,
    ),
    (default_tensor_data, np.int32, ttnn.DataType.BFLOAT4_B, None),
    (
        default_tensor_data,
        np.int32,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.int32, ttnn.DataType.BFLOAT4_B, ttnn.Layout.TILE),
    (default_tensor_data, np.int32, ttnn.DataType.BFLOAT8_B, None),
    (
        default_tensor_data,
        np.int32,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.int32, ttnn.DataType.BFLOAT8_B, ttnn.Layout.TILE),
    (default_tensor_data, np.uint32, ttnn.DataType.BFLOAT4_B, None),
    (
        default_tensor_data,
        np.uint32,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.uint32,
        ttnn.DataType.BFLOAT4_B,
        ttnn.Layout.TILE,
    ),
    (default_tensor_data, np.uint32, ttnn.DataType.BFLOAT8_B, None),
    (
        default_tensor_data,
        np.uint32,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.uint32,
        ttnn.DataType.BFLOAT8_B,
        ttnn.Layout.TILE,
    ),
]

"""cases which violate typecast rules codified in TTNN C++"""
typecast_issue_cases = [
    (default_tensor_data, np.float32, None, ttnn.Layout.ROW_MAJOR),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.FLOAT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.int32,
        ttnn.DataType.FLOAT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.uint32,
        ttnn.DataType.FLOAT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.FLOAT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    # Row-major typecast requires padded_shape()[-1] to be a multiple of 32.
    # default_tensor_data is 3x3, so these are expected runtime failures.
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.BFLOAT16,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.int32,
        ttnn.DataType.BFLOAT16,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        np.uint32,
        ttnn.DataType.BFLOAT16,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.BFLOAT16,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        None,
        ttnn.Layout.ROW_MAJOR,
    ),
]

"""TODO: multiplication cases which get the wrong answer"""
multiplication_issue_cases = [
    (default_tensor_data, np.float32, ttnn.DataType.UINT32, None),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.UINT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.float32, ttnn.DataType.UINT32, ttnn.Layout.TILE),
    (default_tensor_data, np.int32, ttnn.DataType.UINT32, None),
    (
        default_tensor_data,
        np.int32,
        ttnn.DataType.UINT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.int32, ttnn.DataType.UINT32, ttnn.Layout.TILE),
    (default_tensor_data, np.uint32, None, None),
    (default_tensor_data, np.uint32, None, ttnn.Layout.ROW_MAJOR),
    (default_tensor_data, np.uint32, None, ttnn.Layout.TILE),
    (default_tensor_data, np.uint32, ttnn.DataType.UINT32, None),
    (
        default_tensor_data,
        np.uint32,
        ttnn.DataType.UINT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.uint32, ttnn.DataType.UINT32, ttnn.Layout.TILE),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.UINT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.UINT32,
        ttnn.Layout.TILE,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.UINT32,
        None,
    ),
]

"""TODO: division cases which get the wrong answer"""
division_issue_cases = [
    (default_tensor_data, np.float32, ttnn.DataType.INT32, None),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.INT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.float32, ttnn.DataType.INT32, ttnn.Layout.TILE),
    (default_tensor_data, np.float32, ttnn.DataType.UINT32, None),
    (
        default_tensor_data,
        np.float32,
        ttnn.DataType.UINT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.float32, ttnn.DataType.UINT32, ttnn.Layout.TILE),
    (default_tensor_data, np.int32, None, None),
    (default_tensor_data, np.int32, None, ttnn.Layout.ROW_MAJOR),
    (default_tensor_data, np.int32, None, ttnn.Layout.TILE),
    (default_tensor_data, np.int32, ttnn.DataType.INT32, None),
    (
        default_tensor_data,
        np.int32,
        ttnn.DataType.INT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.int32, ttnn.DataType.INT32, ttnn.Layout.TILE),
    (default_tensor_data, np.int32, ttnn.DataType.UINT32, None),
    (
        default_tensor_data,
        np.int32,
        ttnn.DataType.UINT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.int32, ttnn.DataType.UINT32, ttnn.Layout.TILE),
    (default_tensor_data, np.uint32, None, None),
    (default_tensor_data, np.uint32, None, ttnn.Layout.ROW_MAJOR),
    (default_tensor_data, np.uint32, None, ttnn.Layout.TILE),
    (default_tensor_data, np.uint32, ttnn.DataType.INT32, None),
    (
        default_tensor_data,
        np.uint32,
        ttnn.DataType.INT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.uint32, ttnn.DataType.INT32, ttnn.Layout.TILE),
    (default_tensor_data, np.uint32, ttnn.DataType.UINT32, None),
    (
        default_tensor_data,
        np.uint32,
        ttnn.DataType.UINT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (default_tensor_data, np.uint32, ttnn.DataType.UINT32, ttnn.Layout.TILE),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.UINT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.UINT32,
        ttnn.Layout.TILE,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.UINT32,
        None,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.INT32,
        ttnn.Layout.ROW_MAJOR,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.INT32,
        ttnn.Layout.TILE,
    ),
    (
        default_tensor_data,
        ml_dtypes.bfloat16,
        ttnn.DataType.INT32,
        None,
    ),
]


@pytest.mark.parametrize("tensor_data", [default_tensor_data])
@pytest.mark.parametrize("numpy_type", numpy_data_types)
@pytest.mark.parametrize("autograd_type", metal_data_types)
@pytest.mark.parametrize("layout", layouts)
def test_numpy_autograd_conversion(tensor_data, numpy_type, autograd_type, layout):
    # Skip unsupported format cases
    if (tensor_data, numpy_type, autograd_type, layout) in unsupported_format_cases:
        pytest.skip("Unsupported format combination")
    # Skip typecast issue cases
    if (tensor_data, numpy_type, autograd_type, layout) in typecast_issue_cases:
        pytest.skip("Known typecast issue")

    return do_test_numpy_autograd_conversion(
        tensor_data=tensor_data,
        numpy_type=numpy_type,
        autograd_type=autograd_type,
        layout=layout,
        expect_type_exception=False,
        expect_runtime_exception=False,
    )


@pytest.mark.parametrize(
    "tensor_data, numpy_type, autograd_type, layout",
    unsupported_format_cases,
)
def test_numpy_autograd_conversion_expecting_type_error(tensor_data, numpy_type, autograd_type, layout):
    return do_test_numpy_autograd_conversion(
        tensor_data=tensor_data,
        numpy_type=numpy_type,
        autograd_type=autograd_type,
        layout=layout,
        expect_type_exception=True,
        expect_runtime_exception=False,
    )


@pytest.mark.parametrize(
    "tensor_data, numpy_type, autograd_type, layout",
    typecast_issue_cases,
)
def test_numpy_autograd_conversion_expecting_runtime_error(tensor_data, numpy_type, autograd_type, layout):
    return do_test_numpy_autograd_conversion(
        tensor_data=tensor_data,
        numpy_type=numpy_type,
        autograd_type=autograd_type,
        layout=layout,
        expect_type_exception=False,
        expect_runtime_exception=True,
    )


def make_tensors(tensor_data, numpy_type, autograd_type, layout):
    numpy_tensor = np.array(tensor_data, dtype=numpy_type)

    if autograd_type:
        if layout:
            autograd_tensor = ttml.autograd.Tensor.from_numpy(numpy_tensor, layout=layout, new_type=autograd_type)
        else:
            autograd_tensor = ttml.autograd.Tensor.from_numpy(numpy_tensor, new_type=autograd_type)
    else:
        if layout:
            autograd_tensor = ttml.autograd.Tensor.from_numpy(numpy_tensor, layout=layout)
        else:
            autograd_tensor = ttml.autograd.Tensor.from_numpy(numpy_tensor)
    return (numpy_tensor, autograd_tensor)


def assert_binary_result(actual, expected):
    # The default FULL read upcasts BF16 results to FP32, which would make the ULP check too strict.
    actual = actual.to_numpy(precision=ttml.autograd.PreferredPrecision.NATIVE)
    if np.issubdtype(actual.dtype, np.integer):
        np.testing.assert_array_equal(actual, expected)
        return

    dtype = {
        np.dtype(np.float32): torch.float32,
        np.dtype(ml_dtypes.bfloat16): torch.bfloat16,
    }[actual.dtype]
    # NumPy's custom BF16 dtype cannot be passed directly to torch.from_numpy.
    # Restore the output dtype after conversion so ULPs are measured at its precision.
    assert_with_ulp(
        expected_result=torch.from_numpy(expected.astype(np.float32)).to(dtype),
        actual_result=torch.from_numpy(actual.astype(np.float32)).to(dtype),
        ulp_threshold=1,
    )


@pytest.mark.parametrize("tensor_data", [default_tensor_data])
@pytest.mark.parametrize("numpy_type", numpy_data_types)
@pytest.mark.parametrize("autograd_type", metal_data_types)
@pytest.mark.parametrize("layout", layouts)
def test_binary_operators_add(tensor_data, numpy_type, autograd_type, layout):
    # Skip unsupported format cases
    if (tensor_data, numpy_type, autograd_type, layout) in unsupported_format_cases:
        pytest.skip("Unsupported format combination")
    # Skip typecast issue cases
    if (tensor_data, numpy_type, autograd_type, layout) in typecast_issue_cases:
        pytest.skip("Known typecast issue")

    numpy_tensor, autograd_tensor = make_tensors(tensor_data, numpy_type, autograd_type, layout)

    sum = autograd_tensor + autograd_tensor
    assert_binary_result(sum, numpy_tensor + numpy_tensor)


@pytest.mark.parametrize("tensor_data", [default_tensor_data])
@pytest.mark.parametrize("numpy_type", numpy_data_types)
@pytest.mark.parametrize("autograd_type", metal_data_types)
@pytest.mark.parametrize("layout", layouts)
def test_binary_operators_diff(tensor_data, numpy_type, autograd_type, layout):
    # Skip unsupported format cases
    if (tensor_data, numpy_type, autograd_type, layout) in unsupported_format_cases:
        pytest.skip("Unsupported format combination")
    # Skip typecast issue cases
    if (tensor_data, numpy_type, autograd_type, layout) in typecast_issue_cases:
        pytest.skip("Known typecast issue")

    numpy_tensor, autograd_tensor = make_tensors(tensor_data, numpy_type, autograd_type, layout)

    diff = autograd_tensor - autograd_tensor

    assert_binary_result(diff, numpy_tensor - numpy_tensor)


@pytest.mark.parametrize("tensor_data", [default_tensor_data])
@pytest.mark.parametrize("numpy_type", numpy_data_types)
@pytest.mark.parametrize("autograd_type", metal_data_types)
@pytest.mark.parametrize("layout", layouts)
def test_binary_operators_mul(tensor_data, numpy_type, autograd_type, layout):
    # Skip unsupported format cases
    if (tensor_data, numpy_type, autograd_type, layout) in unsupported_format_cases:
        pytest.skip("Unsupported format combination")
    # Skip typecast issue cases
    if (tensor_data, numpy_type, autograd_type, layout) in typecast_issue_cases:
        pytest.skip("Known typecast issue")
    # Skip multiplication issue cases
    if (tensor_data, numpy_type, autograd_type, layout) in multiplication_issue_cases:
        pytest.skip("Known multiplication issue")

    numpy_tensor, autograd_tensor = make_tensors(tensor_data, numpy_type, autograd_type, layout)

    mul = autograd_tensor * autograd_tensor
    mul_float = autograd_tensor * 10.0

    assert_binary_result(mul, numpy_tensor * numpy_tensor)
    assert_binary_result(mul_float, numpy_tensor * 10.0)


@pytest.mark.parametrize("tensor_data", [default_tensor_data])
@pytest.mark.parametrize("numpy_type", numpy_data_types)
@pytest.mark.parametrize("autograd_type", metal_data_types)
@pytest.mark.parametrize("layout", layouts)
def test_binary_operators_div(tensor_data, numpy_type, autograd_type, layout):
    # Skip unsupported format cases
    if (tensor_data, numpy_type, autograd_type, layout) in unsupported_format_cases:
        pytest.skip("Unsupported format combination")
    # Skip typecast issue cases
    if (tensor_data, numpy_type, autograd_type, layout) in typecast_issue_cases:
        pytest.skip("Known typecast issue")
    # Skip division issue cases
    if (tensor_data, numpy_type, autograd_type, layout) in division_issue_cases:
        pytest.skip("Known division issue")

    numpy_tensor, autograd_tensor = make_tensors(tensor_data, numpy_type, autograd_type, layout)

    div = autograd_tensor.__div__(autograd_tensor)

    assert_binary_result(div, numpy_tensor / numpy_tensor)


@pytest.mark.requires_device
@pytest.mark.parametrize("numpy_type", [np.float32, ml_dtypes.bfloat16])
@pytest.mark.parametrize(
    "binary_op, numpy_op",
    [
        pytest.param("__add__", np.add, id="add"),
        pytest.param("__sub__", np.subtract, id="sub"),
        pytest.param("__mul__", np.multiply, id="mul"),
        pytest.param("__div__", np.divide, id="div"),
    ],
)
@pytest.mark.parametrize(
    "lhs_data, rhs_data",
    [
        pytest.param(
            default_tensor_data,
            [[3, 7, 2], [9, 2, 5], [4, 3, 7]],
            id="distinct-positive",
        ),
        pytest.param(
            [[-1.5, 0.25, 3.5], [4.25, -5.5, 0], [7.75, -8.5, 9.25]],
            [[0.5, -3.5, 7], [-2.25, 5.5, 1.5], [3, -0.25, -4.5]],
            id="signed-fractional",
        ),
    ],
)
def test_binary_operators_distinct_operands(numpy_type, binary_op, numpy_op, lhs_data, rhs_data):
    lhs, autograd_lhs = make_tensors(lhs_data, numpy_type, None, ttnn.Layout.TILE)
    rhs, autograd_rhs = make_tensors(rhs_data, numpy_type, None, ttnn.Layout.TILE)

    result = getattr(autograd_lhs, binary_op)(autograd_rhs)

    assert_binary_result(result, numpy_op(lhs, rhs))


_NATIVE = ttml.autograd.PreferredPrecision.NATIVE
_OTHER_FLOAT_DTYPE = {
    ttnn.DataType.BFLOAT16: ttnn.DataType.FLOAT32,
    ttnn.DataType.FLOAT32: ttnn.DataType.BFLOAT16,
}


@pytest.mark.parametrize("dtype", [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32])
def test_assign_keeps_the_storage_dtype(dtype):
    """Loading values into a tensor (checkpoints, safetensors) never changes its precision."""
    shape = (1, 1, 32, 32)
    target = ttml.autograd.Tensor.from_numpy(np.zeros(shape, dtype=np.float32), new_type=dtype)
    values = np.full(shape, 0.5, dtype=np.float32)
    source = ttml.autograd.Tensor.from_numpy(values, new_type=_OTHER_FLOAT_DTYPE[dtype])

    target.assign(source)

    assert target.get_value(_NATIVE).dtype == dtype
    np.testing.assert_array_equal(target.to_numpy(precision=_NATIVE).astype(np.float32), values)


@pytest.mark.parametrize("dtype", [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32])
def test_in_place_initializers_keep_the_storage_dtype(dtype):
    """ttml.init's in-place initializers fill a parameter without changing its precision."""
    parameter = ttml.autograd.Tensor.from_numpy(np.zeros((1, 1, 32, 32), dtype=np.float32), new_type=dtype)

    ttml.init.normal_(parameter, 0.0, 1.0)

    assert parameter.get_value(_NATIVE).dtype == dtype
    assert np.any(parameter.to_numpy(precision=_NATIVE).astype(np.float32) != 0.0)


@pytest.mark.parametrize("dtype", [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32])
def test_assign_numpy_loads_in_the_storage_dtype(dtype):
    """Loaders keep a parameter's dtype: an fp32 one gets the exact values, a bf16 one ml_dtypes' rounding. The
    source here is a read-only, transposed view, which the loaders must read in its logical order."""
    shape = (1, 1, 32, 32)
    base = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    base.setflags(write=False)
    values = base.transpose(0, 1, 3, 2)
    parameter = ttml.autograd.Tensor.from_numpy(np.zeros(shape, dtype=np.float32), new_type=dtype)

    ttml.autograd.assign_numpy(parameter, values)

    assert parameter.get_value(_NATIVE).dtype == dtype
    expected = values if dtype == ttnn.DataType.FLOAT32 else values.astype(ml_dtypes.bfloat16)
    np.testing.assert_array_equal(parameter.to_numpy(precision=_NATIVE), expected)


@pytest.mark.parametrize("shape", [(32,), (32, 64), (1, 32, 64)])
def test_assign_numpy_adds_leading_unit_dims(shape):
    """A weight or bias with fewer than 4 dimensions, as safetensors stores them, loads with leading unit ones."""
    shape_4d = (1,) * (4 - len(shape)) + shape
    values = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    parameter = ttml.autograd.Tensor.from_numpy(np.zeros(shape_4d, dtype=np.float32), new_type=ttnn.DataType.FLOAT32)

    ttml.autograd.assign_numpy(parameter, values)

    np.testing.assert_array_equal(parameter.to_numpy(precision=_NATIVE), values.reshape(shape_4d))


@pytest.mark.parametrize("shape", [(64,), (32, 64), (2, 32, 64)])
def test_assign_numpy_keeps_a_lower_rank_tensors_shape(shape):
    """A tensor below rank 4 keeps its shape: only an array with fewer dimensions than the tensor gets unit ones."""
    values = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    tensor = ttml.autograd.Tensor.from_numpy(np.zeros(shape, dtype=np.float32), new_type=ttnn.DataType.FLOAT32)

    ttml.autograd.assign_numpy(tensor, values)

    assert tuple(tensor.shape()) == shape
    np.testing.assert_array_equal(tensor.to_numpy(precision=_NATIVE), values)


def test_assign_numpy_refuses_an_array_of_another_shape(expect_error):
    """Loading values never resizes a tensor: an array that would land at another shape is refused, the tensor kept."""
    values = np.zeros((1, 1, 32, 32), dtype=np.float32)
    tensor = ttml.autograd.Tensor.from_numpy(values, new_type=ttnn.DataType.FLOAT32)

    with expect_error(ttml.autograd.ShapeMismatchError, r"lands at \(1, 1, 32, 64\) per device"):
        ttml.autograd.assign_numpy(tensor, np.ones((32, 64), dtype=np.float32))

    assert tuple(tensor.shape()) == (1, 1, 32, 32)
    np.testing.assert_array_equal(tensor.to_numpy(precision=_NATIVE), values)


def test_linear_layer_setstate_keeps_the_layer_dtype():
    """__setstate__ loads the weights in the dtype the layer stores them in: an fp32 layer gets the exact values."""
    layer = ttml.modules.LinearLayer(32, 32)
    for tensor in (layer.weight.tensor, layer.bias.tensor):
        tensor.set_value(tensor.get_value(ttml.autograd.PreferredPrecision.FULL))
    rng = np.random.default_rng(0)
    state = {
        "weight": rng.standard_normal((1, 1, 32, 32)).astype(np.float32),
        "bias": rng.standard_normal((1, 1, 1, 32)).astype(np.float32),
    }

    layer.__setstate__(state)

    for name, tensor in (("weight", layer.weight.tensor), ("bias", layer.bias.tensor)):
        assert tensor.get_value(_NATIVE).dtype == ttnn.DataType.FLOAT32, name
        np.testing.assert_array_equal(tensor.to_numpy(precision=_NATIVE), state[name], err_msg=name)


@pytest.mark.parametrize("dtype", [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32])
def test_dtype_is_the_storage_dtype(dtype):
    tensor = ttml.autograd.Tensor.from_numpy(np.zeros((1, 1, 32, 32), dtype=np.float32), new_type=dtype)
    assert tensor.dtype() == dtype


def test_to_numpy_reads_a_bf16_tensor_without_a_device_copy():
    """to_numpy() gives a float32 array for a bf16 tensor, converted on the host: no fp32 copy stays on the device."""
    values = np.random.default_rng(0).standard_normal((1, 1, 64, 64)).astype(np.float32)
    tensor = ttml.autograd.Tensor.from_numpy(values, new_type=ttnn.DataType.BFLOAT16)
    tracker = ttml.core.utils.MemoryUsageTracker

    guard = tracker.begin_capture()
    array = tensor.to_numpy()
    tracker.end_capture("TO_NUMPY")
    usage = tracker.get_dram_usage("TO_NUMPY")
    tracker.clear()
    del guard

    assert array.dtype == np.float32
    np.testing.assert_array_equal(array, values.astype(ml_dtypes.bfloat16).astype(np.float32))
    assert usage.total_allocations - usage.total_deallocations == 0


@pytest.mark.parametrize("dtype", [ttnn.DataType.BFLOAT16, ttnn.DataType.FLOAT32])
def test_to_numpy_reads_a_host_tensor_whose_shape_is_not_tile_aligned(dtype):
    """to_numpy() on the host copy of a tiled tensor whose shape does not fill its tiles returns the logical values: a
    host tensor takes the same path as a device one (cpu() returns it as is, and the conversion to row major runs on
    the host), so no device op is asked to read it."""
    values = np.random.default_rng(1).standard_normal((1, 1, 37, 70)).astype(np.float32)
    tensor = ttml.autograd.Tensor.from_numpy(values, ttnn.Layout.TILE, dtype)
    host = tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE).cpu()
    assert host.storage_type() == ttnn.StorageType.HOST and host.get_layout() == ttnn.Layout.TILE

    array = ttml.autograd.create_tensor(host, False).to_numpy()

    expected = values.astype(ml_dtypes.bfloat16).astype(np.float32) if dtype == ttnn.DataType.BFLOAT16 else values
    assert array.dtype == np.float32 and array.shape == values.shape
    np.testing.assert_array_equal(array, expected)


def test_backward_defaults_to_no_retained_graph():
    tensor = ttml.autograd.Tensor.from_numpy(np.full((1, 1, 32, 32), 2.0, dtype=np.float32))

    tensor.set_requires_grad(True)

    (tensor * 3.0).backward()

    torch.testing.assert_close(ttnn.to_torch(tensor.get_grad()).float(), torch.full((1, 1, 32, 32), 3.0))
