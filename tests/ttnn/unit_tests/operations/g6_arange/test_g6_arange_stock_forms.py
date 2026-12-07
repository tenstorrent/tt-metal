# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3 — the forms the first golden suite pinned as refusals, replayed against stock ttnn.arange.

Each call runs through ttnn.arange and g6_arange with the same arguments; `compare` checks shape, padded shape,
dtype, layout, storage, memory config and every value bit for bit (test_g6_arange_ttnn_calls.compare).
"""

import importlib.util
from pathlib import Path

import pytest
import ttnn

# The comparator lives in the sibling stock-comparison test (the dir is not a package; pytest uses importlib mode).
_spec = importlib.util.spec_from_file_location(
    "_g6_arange_ttnn_calls", Path(__file__).with_name("test_g6_arange_ttnn_calls.py")
)
_calls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_calls)
DEV, compare = _calls.DEV, _calls.compare

F32, U32, BF, I32 = ttnn.float32, ttnn.uint32, ttnn.bfloat16, ttnn.int32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
L1 = ttnn.L1_MEMORY_CONFIG

FORMS = [
    # empty range -> shape (0,), zero volume, no program launched
    pytest.param((5, 5), {"device": DEV, "dtype": F32, "layout": TILE}, id="empty_f32_tile"),
    pytest.param((5, 5), {"device": DEV}, id="empty_default"),
    pytest.param((7, 7, -3), {"device": DEV, "dtype": U32, "memory_config": L1}, id="empty_u32_l1_negstep"),
    pytest.param((0,), {"device": DEV, "dtype": I32, "layout": TILE}, id="empty_end_only"),
    pytest.param((5, 5), {"device": None, "dtype": F32}, id="empty_host"),
    # bool start / end counts as int 0 / 1
    pytest.param((True, 64), {"device": DEV, "dtype": F32, "layout": TILE}, id="bool_start"),
    pytest.param((False, 40), {"device": DEV, "dtype": BF}, id="bool_start_false"),
    pytest.param((-31, True), {"device": DEV, "dtype": I32, "layout": TILE}, id="bool_end"),
    pytest.param((True,), {"device": DEV, "dtype": U32}, id="bool_end_only"),
    pytest.param((True, True), {"device": DEV, "dtype": F32}, id="bool_empty"),
    pytest.param((0, 10, True), {"device": DEV, "dtype": F32}, id="bool_step"),
    pytest.param((True, 64), {"device": None, "dtype": F32, "layout": TILE}, id="bool_start_host"),
    # uint32 wrap of a negative start / a value past 2**32
    pytest.param((-1, 3), {"device": DEV, "dtype": U32}, id="u32_neg_start"),
    pytest.param((-1, 31), {"device": DEV, "dtype": U32, "layout": TILE}, id="u32_neg_tile"),
    pytest.param((-100, 1000, 7), {"device": DEV, "dtype": U32, "memory_config": L1}, id="u32_neg_multicore"),
    pytest.param((3, -5, -1), {"device": DEV, "dtype": U32}, id="u32_neg_step_crosses_zero"),
    pytest.param((2**32 - 1, 2**32 + 1), {"device": DEV, "dtype": U32}, id="u32_overflow"),
    pytest.param((-1, 3), {"device": None, "dtype": U32}, id="u32_neg_host"),
    # stock refuses -> the op refuses with the same kind of error
    pytest.param((0, 10, 0), {"device": DEV, "dtype": F32, "layout": TILE}, id="err_step_zero"),
    pytest.param((5, 5, 0), {"device": DEV, "dtype": F32}, id="err_empty_step_zero"),
]


@pytest.mark.parametrize("args, kwargs", FORMS)
def test_stock_form(device, args, kwargs):
    compare(device, args, kwargs)
