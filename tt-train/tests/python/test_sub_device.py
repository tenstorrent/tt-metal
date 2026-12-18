# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The sub-device split from Python. The tests split off the last two Tensix columns as sub-device 1; sub-device 0 has
the rest."""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

import ttnn
import ttml

pytestmark = pytest.mark.requires_device

LAST_COLUMNS = 2


@pytest.fixture(scope="module")
def device(fresh_device_mesh):
    # Two command queues, for a split with a queue per sub-device.
    with fresh_device_mesh((1, 1), what="a single device", num_command_queues=2):
        yield ttml.autograd.AutoContext.get_instance().get_device()


def _split_off_last_columns(device):
    grid = device.compute_with_storage_grid_size()
    first_columns = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - LAST_COLUMNS - 1, grid.y - 1))
    last_columns = ttnn.CoreRange(ttnn.CoreCoord(grid.x - LAST_COLUMNS, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))
    return [ttnn.CoreRangeSet([first_columns]), ttnn.CoreRangeSet([last_columns])]


@contextlib.contextmanager
def _split(device, queues=ttml.core.SubDeviceQueues.SHARED):
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.load_sub_devices(_split_off_last_columns(device), queues=queues)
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


def test_a_scope_needs_a_split_and_holds_it(device, expect_error):
    with expect_error(RuntimeError, "needs a loaded split"):
        with ttml.core.sub_device(1):
            pass
    with _split(device):
        with ttml.core.sub_device(1):
            with expect_error(RuntimeError, "scopes that are still open"):
                ttml.autograd.AutoContext.get_instance().unload_sub_devices()


def test_ttnn_ops_from_python_need_the_cores(device, expect_error):
    # With more tiles than sub-device 0 has cores, a typecast given no cores spreads over the whole grid.
    x = ttml.autograd.Tensor.from_numpy(
        np.ones((1, 1, 1024, 1024), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    ).get_value()
    with _split(device):
        with expect_error(RuntimeError, "outside sub-device 0"):
            ttnn.typecast(x, ttnn.DataType.FLOAT32)
        y = ttnn.typecast(x, ttnn.DataType.FLOAT32, sub_core_grids=ttml.core.current_cores(device))
    assert y.dtype == ttnn.DataType.FLOAT32


def test_a_queue_per_sub_device(device):
    # Small whole numbers stay exact in bfloat16.
    steps = 100
    ones = ttml.autograd.Tensor.from_numpy(
        np.ones((1, 1, 1024, 1024), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    ).get_value()
    with _split(device, ttml.core.SubDeviceQueues.ONE_PER_SUB_DEVICE):
        assert int(ttnn.get_current_command_queue_id_for_thread()) == 0
        with ttml.core.sub_device(1):
            assert int(ttnn.get_current_command_queue_id_for_thread()) == 1
            total = ones
            for _ in range(steps):
                total = ttnn.add(total, ones, sub_core_grids=ttml.core.current_cores(device))
        assert int(ttnn.get_current_command_queue_id_for_thread()) == 0
        # A read on queue 0 of what sub-device 1 wrote on queue 1 waits for it.
        assert np.all(ttnn.to_torch(total).float().numpy() == steps + 1)
