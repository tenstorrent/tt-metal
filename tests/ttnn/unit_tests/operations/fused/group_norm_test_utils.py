# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the GroupNorm tests."""

import pytest
import ttnn

from tt_py_test_utils_common.utility_functions import is_quasar


def gn_mask_dtype(dtype=ttnn.bfloat8_b):
    """Data type for a GroupNorm input mask: ``dtype`` on WH/BH, bf16 in place of bfp8 on Quasar.

    Quasar has no block-float formats, so a bfp8 mask fails program validation there.
    """
    if dtype == ttnn.bfloat8_b and is_quasar():
        return ttnn.bfloat16
    return dtype


def skip_if_grid_too_small(device, grid):
    """Skip when ``grid`` (a ttnn.CoreGrid) does not fit in the device's compute grid."""
    available = device.compute_with_storage_grid_size()
    if grid.x > available.x or grid.y > available.y:
        pytest.skip(f"needs a {grid.x}x{grid.y} grid; device grid is {available.x}x{available.y}")
