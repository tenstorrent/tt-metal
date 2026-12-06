# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC HC-read step 1 (QWEN4_HC_GATE_ROWS, ``gr_read(gate_rows=n)``): host test of the row-extent arithmetic, of the kernels' use of it (the full-tile calls are gone, the defaults are the
old code) and of the flag wiring (default OFF; the live rows of the plain / MTP V2 layouts).  The bit-equality of the live rows is the simulator test ``tests/perf/hcdense/sim_gate_rows.py``."""
import re
from pathlib import Path

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr

KERNELS = Path(__file__).resolve().parents[1] / "ttnn" / "fused" / "gr_read" / "kernels"


@pytest.mark.parametrize(
    "rows, want",
    [(None, (0, 8)), (0, (0, 8)), (-3, (0, 8))]
    + [(n, (1, 2)) for n in (1, 2, 3, 4)]
    + [(n, (1, 4)) for n in (5, 6, 7, 8)]
    + [(n, (1, 6)) for n in (9, 12)]
    + [(n, (1, 8)) for n in (13, 16)]
    + [(n, (0, 8)) for n in (17, 24, 32)],
)
def test_gate_params(rows, want):
    assert grr.gate_params(rows) == want


def test_gate_extent_covers_the_live_prefix():
    """2 * gate_it rows are visited (R: faces 0 and 1 = rows 0..15) and that is always >= the live rows; the whole tile above 16 rows."""
    for n in range(1, 33):
        r, it = grr.gate_params(n)
        assert (2 * it >= n and it <= 8) if r else (n > 16 and it == 8)
        assert it % 2 == 0  # an iteration is 4 rows of one column parity: the unit is 2 iterations


def test_kernels_use_the_row_extent_and_nothing_else():
    code = lambda f: "\n".join(
        ln.split("//")[0] for ln in (KERNELS / f).read_text().splitlines()
    )  # noqa: E731  (comments dropped)
    w, r = code("hr_worker_compute.cpp"), code("hr_red_compute.cpp")
    for src in (w, r):
        assert (
            "VectorMode::RC, fast" not in src and "sigmoid_tile<VectorMode::RC" not in src
        )  # no full-tile sigmoid left
        assert "silu_tile<" not in src
        assert 'get_named_compile_time_arg_val("gate_r")' in src and 'get_named_compile_time_arg_val("gate_it")' in src
    assert (
        w.count("sigmoid_tile<gate_vm, fast_sigmoid, sigmoid_fp32, gate_it>(b)") == 2
    )  # pipelined and unpipelined gate
    assert w.count("mul_binary_tile<true, gate_it>(b, branches + b, b, gate_vm)") == 2
    assert (
        len(re.findall(r"add_binary_tile<ckernel::DstRoundingMode::Default, true, gate_it>\([^)]*, gate_vm\)", w)) == 6
    )
    assert "add_binary_tile<ckernel::DstRoundingMode::Default, true>(" not in w  # every add is bounded
    assert "sigmoid_tile<gate_vm, false, false, gate_it>(0)" in r
    assert "calculate_silu, (false, gate_it), 0, gate_vm" in r  # silu_tile<false> with the extent
    assert (
        "mul_unary_tile<true>(0, 0x40000000u)" in r
    )  # the x2 of the injection tile stays whole-tile (one op, no iterations argument)


def test_defaults_are_the_full_tile_code():
    """gate_rows unset -> (0, 8): RC and 8 iterations are the defaults of every API called, i.e. the program of the plain gate."""
    assert grr.gate_params(None) == (0, 8)


def test_flag_wiring(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd

    class Hc:
        gate_rows = None

    layer = object.__new__(mbd.ConverterLayer)
    layer.hc = {"attn": Hc(), "mlp": Hc()}
    monkeypatch.delenv("QWEN4_HC_GATE_ROWS", raising=False)
    assert mbd.gate_rows_on() is False  # default OFF
    layer.set_hc_live_rows(4)
    assert [h.gate_rows for h in layer.hc.values()] == [None, None]
    monkeypatch.setenv("QWEN4_HC_GATE_ROWS", "0")
    layer.set_hc_live_rows(4)
    assert [h.gate_rows for h in layer.hc.values()] == [None, None]
    monkeypatch.setenv("QWEN4_HC_GATE_ROWS", "1")
    layer.set_hc_live_rows(4)  # plain decode: B live rows
    assert [h.gate_rows for h in layer.hc.values()] == [4, 4]

    class Shift:
        live = 4

    class Mix:
        chip = 0

    layer.kind, layer.mix = "qsa", Mix()
    layer.set_hc_live_rows(2 * Shift.live)  # MTP V2 round k = 1: 2 B rows
    assert [h.gate_rows for h in layer.hc.values()] == [8, 8]
    assert (
        grr.gate_params(8) == (1, 4) and grr.gate_params(3 * 4) == (1, 6) and grr.gate_params(4 * 4) == (1, 8)
    )  # k = 2 / 3 at B = 4: 12 / 16 rows
