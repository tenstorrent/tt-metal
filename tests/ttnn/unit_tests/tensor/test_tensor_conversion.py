# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import os
import pathlib

import torch
import numpy as np

import ttnn
from tests.ttnn.utils_for_testing import (
    align_tensor_dtype,
    tt_dtype_to_torch_dtype,
    tt_dtype_to_np_dtype,
    TORCH_INTEGER_DTYPES,
    NP_INTEGER_DTYPES,
)

pytestmark = pytest.mark.use_module_device


@pytest.mark.parametrize("convert_to_device", [True, False])
@pytest.mark.parametrize(
    "tt_dtype",
    [
        ttnn.uint8,
        ttnn.int8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int32,
        ttnn.float32,
        ttnn.bfloat16,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
    ],
)
@pytest.mark.parametrize("shape", [(2, 3, 64, 96)])
@pytest.mark.parametrize("python_lib", [torch, np])
def test_tensor_conversion_with_tt_dtype(python_lib, shape, tt_dtype, convert_to_device, device):
    torch.manual_seed(0)

    if python_lib == torch:
        dtype = tt_dtype_to_torch_dtype[tt_dtype]

        if dtype in TORCH_INTEGER_DTYPES:
            py_tensor = torch.randint(torch.iinfo(dtype).min, torch.iinfo(dtype).max, shape, dtype=dtype)
        else:
            py_tensor = torch.rand(shape, dtype=dtype)

        from torch import allclose

    elif python_lib == np:
        if tt_dtype == ttnn.bfloat16:
            pytest.skip("ttnn.bfloat16 dtype is not supported yet for numpy tensors!")
        dtype = tt_dtype_to_np_dtype[tt_dtype]

        if dtype in NP_INTEGER_DTYPES:
            py_tensor = np.random.randint(np.iinfo(dtype).min, np.iinfo(dtype).max, shape, dtype=dtype)
        else:
            py_tensor = np.random.random(shape).astype(dtype=dtype)

        from numpy import allclose

    tt_tensor = ttnn.Tensor(py_tensor, tt_dtype)
    if tt_dtype in {ttnn.bfloat8_b, ttnn.bfloat4_b}:
        assert tt_tensor.layout == ttnn.TILE_LAYOUT
    else:
        assert tt_tensor.layout == ttnn.ROW_MAJOR_LAYOUT

    if convert_to_device:
        tt_tensor = tt_tensor.to(device)
        tt_tensor = tt_tensor.cpu()

    if python_lib == torch:
        py_tensor_after_round_trip = tt_tensor.to_torch()
    elif python_lib == np:
        py_tensor_after_round_trip = tt_tensor.to_numpy()

    py_tensor_after_round_trip = align_tensor_dtype(py_tensor_after_round_trip, py_tensor.dtype)

    assert py_tensor.dtype == py_tensor_after_round_trip.dtype
    assert py_tensor.shape == py_tensor_after_round_trip.shape

    allclose_kwargs = {}
    if tt_dtype == ttnn.bfloat8_b:
        allclose_kwargs = dict(atol=1e-2)
    elif tt_dtype == ttnn.bfloat4_b:
        allclose_kwargs = dict(atol=0.2)

    passing = allclose(py_tensor, py_tensor_after_round_trip, **allclose_kwargs)
    assert passing


string_to_torch_dtype = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float,
}

string_to_np_dtype = {
    "uint8": np.ubyte,
    "int8": np.byte,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "float16": np.float16,
    "float32": np.float32,
}


@pytest.mark.parametrize("convert_to_device", [True, False])
@pytest.mark.parametrize(
    "python_dtype_str",
    [
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "bfloat16",
        "float16",
        "float32",
    ],
)
@pytest.mark.parametrize("shape", [(2, 3, 64, 96)])
@pytest.mark.parametrize("python_lib", [torch, np])
def test_tensor_conversion_with_python_dtype(python_lib, shape, python_dtype_str, convert_to_device, device):
    torch.manual_seed(0)

    if python_lib == torch:
        dtype = string_to_torch_dtype[python_dtype_str]

        if dtype in TORCH_INTEGER_DTYPES:
            py_tensor = torch.randint(torch.iinfo(dtype).min, torch.iinfo(dtype).max, shape, dtype=dtype)
        else:
            py_tensor = torch.rand(shape, dtype=dtype)

        from torch import allclose

    elif python_lib == np:
        if python_dtype_str in ("bfloat16", "float16"):
            pytest.skip("{} dtype is not supported yet for numpy tensors!".format(python_dtype_str))
        dtype = string_to_np_dtype[python_dtype_str]

        if dtype in NP_INTEGER_DTYPES:
            py_tensor = np.random.randint(np.iinfo(dtype).min, np.iinfo(dtype).max, shape, dtype=dtype)
        else:
            py_tensor = np.random.random(shape).astype(dtype=dtype)

        from numpy import allclose

    tt_tensor = ttnn.Tensor(py_tensor)

    if convert_to_device:
        tt_tensor = tt_tensor.to(device)
        tt_tensor = tt_tensor.cpu()

    if python_lib == torch:
        py_tensor_after_round_trip = tt_tensor.to_torch()
    elif python_lib == np:
        py_tensor_after_round_trip = tt_tensor.to_numpy()

    if python_dtype_str in ("int64", "float16"):
        pytest.xfail(
            "{} dtype is incorrectly handled in ttnn tensors, so roundtrip tests are not working!".format(
                python_dtype_str
            )
        )

    py_tensor_after_round_trip = align_tensor_dtype(py_tensor_after_round_trip, py_tensor.dtype)

    assert py_tensor.dtype == py_tensor_after_round_trip.dtype
    assert py_tensor.shape == py_tensor_after_round_trip.shape

    allclose_kwargs = {}

    passing = allclose(py_tensor, py_tensor_after_round_trip, **allclose_kwargs)
    assert passing


@pytest.mark.parametrize("height,width", [(1, 32), (1, 96), (1, 65), (2, 96), (1, 262144)])
@pytest.mark.parametrize("pad_value", [512.0, -384.0])
def test_tiled_readback_with_nonzero_padding(device, height, width, pad_value):
    values = torch.arange(height * width, dtype=torch.int32).remainder(127) - 63
    expected = values.to(torch.bfloat16).reshape(1, 1, height, width)
    tiles = ttnn.from_torch(expected, layout=ttnn.TILE_LAYOUT, pad_value=pad_value, device=device)
    actual = ttnn.to_torch(ttnn.from_device(tiles))
    assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))

    if width != 262144:
        reuploaded = ttnn.from_torch(actual, layout=ttnn.TILE_LAYOUT, device=device)
        consumed = ttnn.to_torch(ttnn.add(reuploaded, 1))
        assert torch.equal(consumed.view(torch.uint16), (expected + 1).view(torch.uint16))
