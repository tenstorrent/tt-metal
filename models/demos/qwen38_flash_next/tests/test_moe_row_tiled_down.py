# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The routed down projection at speculative verify shapes, one tile row at a time (tt/moe.py row_tiled_down /
Qwen38MoE._routed_down): host tests, no device. The Galaxy side (time and bitwise vs the plain step's rows) is
test_galaxy_moe_verify_rows (targets routed / routed-whole-down, test_moe_rows_bitwise_vs_plain)."""

from types import SimpleNamespace

import pytest

from models.demos.qwen38_flash_next.tt import moe as moe_module
from models.demos.qwen38_flash_next.tt.moe import Qwen38MoE, row_tiled_down

T = 32


@pytest.mark.parametrize(
    "m, glue, want",
    [
        (T, True, False),  # a plain decode step: one tile row, the view split already
        (2 * T, True, True),  # k = 1
        (3 * T, True, True),
        (4 * T, True, True),  # k = 3, the largest verify width kept in L1
        (5 * T, True, False),  # past the verify widths (prefill-sized)
        (2 * T, False, False),  # without the decode glue: the whole-m path
        (40, True, False),  # not whole tile rows
    ],
)
def test_which_shapes_run_one_tile_row_at_a_time(m, glue, want):
    assert row_tiled_down(m, glue) is want


def _fake(monkeypatch, glue):
    log = []
    monkeypatch.setattr(
        moe_module.ttnn,
        "slice",
        lambda t, start, end, memory_config=None: log.append(("slice", start[2], end[2])) or f"row{start[2] // T}",
    )
    monkeypatch.setattr(
        moe_module.ttnn,
        "concat",
        lambda parts, dim, memory_config=None: log.append(("concat", tuple(parts), dim)) or "joined",
    )
    monkeypatch.setattr(moe_module.ttnn, "deallocate", lambda t: log.append(("free", t)))
    moe = SimpleNamespace(cfg=SimpleNamespace(decode_glue=glue))
    moe._down_one = lambda act, n, m, mem: log.append(("down", act, m)) or f"out[{act}]"
    act = SimpleNamespace(shape=(1, 1, 2 * T, 16 * 640))
    return moe, act, log


def test_a_verify_shape_runs_the_decode_program_per_tile_row(monkeypatch):
    moe, act, log = _fake(monkeypatch, glue=True)
    out = Qwen38MoE._routed_down(moe, act, n=8, m=2 * T, mem="L1")
    assert out == "joined"
    assert log == [
        ("slice", 0, T),
        ("down", "row0", T),  # m = 32: the plain step's split view and tuned program
        ("slice", T, 2 * T),
        ("down", "row1", T),
        ("free", act),
        ("concat", ("out[row0]", "out[row1]"), 2),  # rows joined on the token dim (tile-aligned)
        ("free", "out[row0]"),
        ("free", "out[row1]"),
    ]


def test_without_the_glue_the_whole_m_runs_at_once(monkeypatch):
    moe, act, log = _fake(monkeypatch, glue=False)
    assert Qwen38MoE._routed_down(moe, act, n=8, m=2 * T, mem="DRAM") == f"out[{act}]"
    assert log == [("down", act, 2 * T)]
