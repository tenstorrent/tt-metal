# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""custom_mm audit 1 host guards (E1/E2): the inconsistent GateUpStream configurations are refused at construction."""

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs


@pytest.fixture(autouse=True)
def _no_mesh(monkeypatch):
    monkeypatch.setattr(xs._BankStreamOp, "__init__", lambda self, mesh, readers, exclude=(): setattr(self, "banks", 8))


def make(defines, x_rows):
    return xs.GateUpStream(None, 2048, 512, readers=2, defines=defines, x_rows=x_rows)


def test_stock_and_compute_only_short_tile_are_allowed():
    make([], 32)
    make([("COMPUTE_ONLY", "1")], 8)
    make([("COMPUTE_ONLY", "1"), ("NO_EPI", "1"), ("USE_CUSTOM_MM", "1")], 8)


def test_short_tile_without_compute_only_is_refused(expect_error):
    with expect_error(AssertionError, match="COMPUTE_ONLY"):
        make([], 8)


@pytest.mark.parametrize("rows", [3, 16, 32])
def test_custom_mm_needs_a_legal_in0_height(rows, expect_error):
    with expect_error(AssertionError):
        make([("COMPUTE_ONLY", "1"), ("NO_EPI", "1"), ("USE_CUSTOM_MM", "1")], rows)


def test_custom_mm_without_no_epi_is_refused(expect_error):
    with expect_error(AssertionError, match="NO_EPI"):
        make([("COMPUTE_ONLY", "1"), ("USE_CUSTOM_MM", "1")], 8)
