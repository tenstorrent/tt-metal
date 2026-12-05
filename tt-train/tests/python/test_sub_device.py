# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttml's sub-device split from Python: the device is split into sub-device 0 (every Tensix column but the last two)
and sub-device 1 (the last two columns)."""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

import ttnn
import ttml

pytestmark = pytest.mark.requires_device

COLLECTIVE_COLUMNS = 2


@pytest.fixture(scope="module")
def device(fresh_device_mesh):
    with fresh_device_mesh((1, 1), what="a single device"):
        yield ttml.autograd.AutoContext.get_instance().get_device()


@contextlib.contextmanager
def _split():
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.load_sub_devices(ttml.core.split_last_columns(ctx.get_device(), COLLECTIVE_COLUMNS))
    try:
        yield
    finally:
        ctx.unload_sub_devices()


def test_placement_follows_the_scope(device):
    assert ttml.core.sub_core_grids() is None
    with _split():
        compute = ttml.core.sub_core_grids()
        with ttml.core.sub_device(1):
            collectives = ttml.core.sub_core_grids()
        assert ttml.core.sub_core_grids() == compute
        assert compute.subtract(collectives) == compute
    assert ttml.core.sub_core_grids() is None


def test_a_scope_object_opens_once(device, expect_error):
    with _split():
        scope = ttml.core.sub_device(1)
        with scope:
            with expect_error(RuntimeError, "already open"):
                with scope:
                    pass
            assert ttml.core.sub_core_grids() == ttml.core.split_last_columns(device, COLLECTIVE_COLUMNS)[1]


def test_ttnn_ops_from_python_need_the_placement(device, expect_error):
    # More tiles than sub-device 0 has cores, so an unplaced typecast spreads over the whole grid.
    x = ttml.autograd.Tensor.from_numpy(
        np.ones((1, 1, 1024, 1024), dtype=np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16
    ).get_value()
    with _split():
        with expect_error(RuntimeError, "outside sub-device 0"):
            ttnn.typecast(x, ttnn.DataType.FLOAT32)
        y = ttnn.typecast(x, ttnn.DataType.FLOAT32, sub_core_grids=ttml.core.sub_core_grids())
    assert y.dtype == ttnn.DataType.FLOAT32
