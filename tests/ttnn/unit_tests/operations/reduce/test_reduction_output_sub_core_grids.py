# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import contextlib

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_allclose, assert_equal
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

pytestmark = pytest.mark.use_module_device

# No result equals this, so the checks see every value of the preallocated output overwritten.
SENTINEL = 1000.0


def last_two_columns(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(grid.x - 2, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})


@contextlib.contextmanager
def sub_devices(device, *cores):
    manager = device.create_sub_device_manager([ttnn.SubDevice([c]) for c in cores], 0)
    device.load_sub_device_manager(manager)
    try:
        yield
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


def sub_device_layouts(device, cores):
    # Each layout catches a different misplacement. With `cores` as the only sub-device, Metal refuses any kernel
    # off them ("in no sub-device"). With the rest of the compute grid as another sub-device, it also refuses a
    # circular or dataflow buffer or semaphore that reaches off them, but runs a program that lies wholly on the
    # rest. So the placed tests run under both.
    grid = device.compute_with_storage_grid_size()
    full_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    return [(cores,), (full_grid.subtract(cores), cores)]


def preallocated(shape, device):
    return ttnn.from_torch(
        torch.full(shape, SENTINEL, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )


@pytest.mark.parametrize("placed", [True, False], ids=["sub_core_grids", "full_grid"])
@skip_for_slow_dispatch()
def test_sum_output_sub_core_grids(device, placed):
    # The W reduce and the copy into output each work on 34 tiles, more than the cores of two columns.
    # Sums of 64 integers in [-2, 2] are exact in bfloat16.
    torch.manual_seed(0)
    torch_input = torch.randint(-2, 3, (1, 1, 1088, 64)).to(torch.bfloat16)
    expected = torch.sum(torch_input.float(), dim=-1, keepdim=True).to(torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    cores = last_two_columns(device)
    placement = {"sub_core_grids": cores} if placed else {}
    for sub_device_cores in sub_device_layouts(device, cores) if placed else [None]:
        output = preallocated(expected.shape, device)
        with sub_devices(device, *sub_device_cores) if sub_device_cores else contextlib.nullcontext():
            result = ttnn.sum(input_tensor, dim=-1, keepdim=True, output=output, **placement)
            assert result.buffer_address() == output.buffer_address()
            assert_equal(expected, ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("placed", [True, False], ids=["sub_core_grids", "full_grid"])
@skip_for_slow_dispatch()
def test_mean_output_sub_core_grids(device, dtype, placed):
    # The mean of a whole [B, 1, T, 1] loss into a preallocated bfloat16 [1, 1, 1, 1]. Its 128 tiles would spread
    # the first steps past two columns without placement.
    # A float32 loss also converts to bfloat16 in the copy into output.
    torch.manual_seed(0)
    torch_loss = torch.rand(2, 1, 2048, 1).to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)
    expected = torch_loss.float().mean().reshape(1, 1, 1, 1)
    loss = ttnn.from_torch(torch_loss, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    cores = last_two_columns(device)
    placement = {"sub_core_grids": cores} if placed else {}
    for sub_device_cores in sub_device_layouts(device, cores) if placed else [None]:
        output = preallocated((1, 1, 1, 1), device)
        with sub_devices(device, *sub_device_cores) if sub_device_cores else contextlib.nullcontext():
            result = ttnn.mean(loss, keepdim=True, output=output, **placement)
            assert result.buffer_address() == output.buffer_address()
            assert_allclose(expected, ttnn.to_torch(output).float(), rtol=1e-2, atol=1e-2)
