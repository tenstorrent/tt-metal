# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""custom_mm audit 1 host guards (E1/E2): the inconsistent GateUpStream configurations are refused at construction."""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cmm


def _fake_init(self, mesh, readers, exclude=()):
    self.banks = 8
    self.assignments = [None] * (8 * readers)


@pytest.fixture(autouse=True)
def _no_mesh(monkeypatch):
    monkeypatch.setattr(xs._BankStreamOp, "__init__", _fake_init)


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


# ---- pass 2 (audit 2 E3): geometry and tensor guards of the short-tile programs


def test_pass2_default_geometry_is_accepted():
    gu = cmm.GateUpStreamCmm(None, 2048, 512, 64, rows=8, readers=2)
    assert (gu.pairs, gu.it, len(gu.assignments)) == (1, 16, 16)  # pairs = 1 per core (the request text said 4: wrong)
    dn = cmm.DownStreamCmm(None, 2048, 512, 64, rows=8, readers=2)
    assert (dn.cols, dn.ht) == (4, 64)


def test_pass2_gate_up_unwritten_act_pages_are_refused(expect_error):
    with expect_error(AssertionError, match="geometry"):
        cmm.GateUpStreamCmm(
            None, 2048, 640, 64, rows=8, readers=2
        )  # it = 20: 16 cores x 1 pair leaves 4 act pages unwritten


def test_pass2_down_cols_above_four_are_refused(expect_error):
    with expect_error(AssertionError):
        cmm.DownStreamCmm(None, 4096, 512, 64, rows=8, readers=2)  # 8 columns per core do not fit DEST


def _t(dtype, layout, shape):
    return SimpleNamespace(dtype=dtype, layout=layout, shape=shape)


def _gu_args(**over):
    a = dict(
        x=_t(ttnn.bfloat16, ttnn.TILE_LAYOUT, (1, 1, 32, 2048)),
        ids=_t(ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, (1, 128)),
        scores=_t(ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (64, 32)),
        weights=_t(ttnn.bfloat4_b, ttnn.TILE_LAYOUT, (1, 1, 1, 1)),
        ident=_t(ttnn.bfloat4_b, ttnn.TILE_LAYOUT, (1, 1, 32, 32)),
        act=_t(ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (64 * 16, 8 * 32)),
    )
    a.update(over)
    return a


def test_pass2_tensor_guards_accept_the_model_tensors():
    cmm.GateUpStreamCmm(None, 2048, 512, 64, rows=8, readers=2).check_tensors(**_gu_args())


@pytest.mark.parametrize(
    "name, bad",
    [
        ("ids", _t(ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, (1, 128))),  # wrong dtype: ids[0] would be garbage
        ("scores", _t(ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (32, 32))),  # fewer experts than the id range
        ("act", _t(ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (64 * 16, 4 * 32))),  # act of another rows value
        ("x", _t(ttnn.bfloat16, ttnn.TILE_LAYOUT, (1, 1, 32, 1024))),  # another hidden size
        ("ident", _t(ttnn.bfloat16, ttnn.TILE_LAYOUT, (1, 1, 32, 32))),  # not the bfp4 identity
    ],
)
def test_pass2_tensor_guards_refuse_mismatches(name, bad, expect_error):
    with expect_error(AssertionError, match=name):
        cmm.GateUpStreamCmm(None, 2048, 512, 64, rows=8, readers=2).check_tensors(**_gu_args(**{name: bad}))


def test_pass2_down_tensor_guards(expect_error):
    dn = cmm.DownStreamCmm(None, 2048, 512, 64, rows=8, readers=2)
    ok = dict(
        act=_t(ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (64 * 16, 8 * 32)),
        ids=_t(ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, (1, 128)),
        weights=_t(ttnn.bfloat4_b, ttnn.TILE_LAYOUT, (1,)),
        out=_t(ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (64, 8 * 32)),
    )
    dn.check_tensors(**ok)
    with expect_error(AssertionError, match="out"):
        dn.check_tensors(**{**ok, "out": _t(ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (32, 8 * 32))})
