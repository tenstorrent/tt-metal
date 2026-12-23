# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""What the Python bindings of the sub-device split add: scopes as context managers, the current sub-device's cores
reaching ttnn ops, explicit ordering, and the choice of queues. tests/core/sub_devices_test.cpp tests the split itself,
including that waits order work. The tests split off the last two Tensix columns as sub-device 1; sub-device 0 has the
rest."""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

import ttnn
import ttml

pytestmark = pytest.mark.requires_device

LAST_COLUMNS = 2


@pytest.fixture(scope="module")
def device():
    return ttml.autograd.AutoContext.get_instance().get_device()


def _split_off_last_columns(device):
    grid = device.compute_with_storage_grid_size()
    first_columns = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - LAST_COLUMNS - 1, grid.y - 1))
    last_columns = ttnn.CoreRange(ttnn.CoreCoord(grid.x - LAST_COLUMNS, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))
    return [ttnn.CoreRangeSet([first_columns]), ttnn.CoreRangeSet([last_columns])]


@contextlib.contextmanager
def _split(device, **options):
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.load_sub_devices(_split_off_last_columns(device), **options)
    try:
        yield
    finally:
        ctx.unload_sub_devices()


def test_the_scope_chooses_where_work_runs(device):
    assert ttml.core.current_cores(device) is None
    assert ttml.core.current_sub_device(device) is None
    grid = device.compute_with_storage_grid_size()
    first_columns, last_columns = _split_off_last_columns(device)
    with _split(device):
        assert ttml.core.current_cores(device) == first_columns
        assert ttml.core.current_grid_size(device) == ttnn.CoreCoord(grid.x - LAST_COLUMNS, grid.y)
        with ttml.core.sub_device(1):
            assert ttml.core.current_cores(device) == last_columns
            assert ttml.core.current_sub_device(device) == ttnn.SubDeviceId(1)
        assert ttml.core.current_cores(device) == first_columns
    assert ttml.core.current_cores(device) is None


def test_a_scope_object_opens_once(device, expect_error):
    with _split(device):
        scope = ttml.core.sub_device(1)
        with scope:
            with expect_error(RuntimeError, "already open"):
                with scope:
                    pass
            assert ttml.core.current_sub_device(device) == ttnn.SubDeviceId(1)
        assert ttml.core.current_sub_device(device) == ttnn.SubDeviceId(0)


def test_scopes_close_innermost_first(device, expect_error):
    with _split(device):
        outer = ttml.core.sub_device(1)
        inner = ttml.core.sub_device(0)
        outer.__enter__()
        inner.__enter__()
        try:
            with expect_error(RuntimeError, "opened after it, was still open"):
                outer.__exit__(None, None, None)
            # The split refuses new scopes and work until it is unloaded.
            with expect_error(RuntimeError, "The sub-device split failed"):
                with ttml.core.sub_device(1):
                    pass
        finally:
            inner.__exit__(None, None, None)
    with _split(device):
        with ttml.core.sub_device(1):
            assert ttml.core.current_sub_device(device) == ttnn.SubDeviceId(1)


def test_a_failing_scope_keeps_the_exception_on_its_way_out(device, expect_error):
    with _split(device):
        outer = ttml.core.sub_device(1)
        inner = ttml.core.sub_device(0)
        outer.__enter__()
        inner.__enter__()
        error = ValueError("the error on its way out")
        # Closing out of order still fails the split, but doesn't replace the exception leaving the scope.
        assert outer.__exit__(type(error), error, None) is False
        with expect_error(RuntimeError, "opened after it, was still open"):
            with ttml.core.sub_device(1):
                pass
        # The inner scope is still open, but a failed split unloads anyway.


def test_a_scope_takes_the_sub_device_current_sub_device_gives(device):
    with _split(device):
        with ttml.core.sub_device(ttnn.SubDeviceId(1)):
            last_columns = ttml.core.current_sub_device(device)
        with ttml.core.sub_device(last_columns):
            assert ttml.core.current_sub_device(device) == ttnn.SubDeviceId(1)


def test_the_current_cores_reach_ttnn_ops(device):
    # With more tiles than sub-device 0 has cores, a typecast given no cores would spread over the whole grid.
    x = ttml.autograd.Tensor.from_numpy(
        np.ones((1, 1, 1024, 1024), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    ).get_value()
    with _split(device):
        for sub_device in (0, 1):
            with ttml.core.sub_device(sub_device):
                y = ttnn.typecast(x, ttnn.DataType.FLOAT32, sub_core_grids=ttml.core.current_cores(device))
            assert y.dtype == ttnn.DataType.FLOAT32


def test_explicit_ordering_and_its_waits_reach_python(device):
    values = (np.arange(64 * 64, dtype=np.float32) % 8).reshape(1, 1, 64, 64)
    x = ttml.autograd.Tensor.from_numpy(values, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16).get_value()
    with _split(device, ordering=ttml.core.SubDeviceOrdering.EXPLICIT):
        with ttml.core.sub_device(1):
            doubled = ttnn.add(x, x, sub_core_grids=ttml.core.current_cores(device))
        ttml.core.wait_for_sub_device(device, ttnn.SubDeviceId(1))
        tripled = ttnn.add(doubled, x, sub_core_grids=ttml.core.current_cores(device))
        result = ttml.autograd.create_tensor(tripled, False).to_numpy()
    np.testing.assert_array_equal(result, 3 * values)


def test_a_wait_needs_a_sub_device_of_the_split(device, expect_error):
    ttml.core.wait_for_sub_device(device, 1)  # Does nothing without a split.
    with _split(device, ordering=ttml.core.SubDeviceOrdering.EXPLICIT):
        with expect_error(RuntimeError, "The split has no sub-device 2"):
            ttml.core.wait_for_sub_device(device, 2)
    with _split(device, ordering=ttml.core.SubDeviceOrdering.IN_ORDER):
        ttml.core.wait_for_sub_device(device, 1)  # Every switch waits, so this does nothing.


def test_the_choice_of_queues_reaches_python(device, expect_error):
    # The device has one command queue, too few for a queue per sub-device.
    with expect_error(RuntimeError, "a command queue for each of the split's 2 sub-devices, but the device has 1"):
        ttml.autograd.AutoContext.get_instance().load_sub_devices(
            _split_off_last_columns(device),
            ordering=ttml.core.SubDeviceOrdering.EXPLICIT,
            queues=ttml.core.SubDeviceQueues.ONE_PER_SUB_DEVICE,
        )
    with _split(device, queues=ttml.core.SubDeviceQueues.SHARED):
        assert ttml.core.current_sub_device(device) == ttnn.SubDeviceId(0)
