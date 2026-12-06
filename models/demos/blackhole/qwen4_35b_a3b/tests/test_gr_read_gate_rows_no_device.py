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


@pytest.mark.parametrize(
    "mode, B, flag, raises",
    [
        ("ple", 4, "1", True),  # the refused combination
        ("ple", 8, "1", True),
        ("ple", 4, None, False),  # flag off: ple unchanged
        ("ple", 4, "0", False),
        ("moe", 4, "1", False),  # the validated combination (default dead-row mode)
        ("off", 4, "1", False),
        ("ple", 16, "1", False),  # B = 16: no dead rows, ple is effectively off
    ],
)
def test_gate_rows_refuses_ple_dead_rows(monkeypatch, expect_error, mode, B, flag, raises):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2

    monkeypatch.delenv("QWEN4_HC_GATE_ROWS", raising=False)
    if flag is not None:
        monkeypatch.setenv("QWEN4_HC_GATE_ROWS", flag)
    if raises:
        with expect_error(ValueError, "QWEN4_HC_GATE_ROWS=1.*'moe'"):
            mtp_v2.check_gate_rows(mode, B)
    else:
        mtp_v2.check_gate_rows(mode, B)


def test_mtp_v2_model_refuses_before_building_layers(monkeypatch, expect_error):
    """The ValueError comes before ``Qwen4Model.__init__`` (no layer / device work happens for a refused configuration); V2Ctx repeats it as a backstop."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as mdl
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2

    built = []
    monkeypatch.setattr(mdl.Qwen4Model, "__init__", lambda self, *a, **kw: built.append(1))
    monkeypatch.setenv("QWEN4_HC_GATE_ROWS", "1")
    opts = mdl.ModelOptions(mtp_lanes=True, live=4, v2_dead_rows="ple")
    with expect_error(ValueError, "v2_dead_rows='ple'"):
        mtp_v2.MtpV2Model(None, None, options=opts)
    assert built == []
    with expect_error(ValueError, "v2_dead_rows='ple'"):
        mtp_v2.V2Ctx(None, 4, 2, {}, dead_rows="ple")  # backstop fires before any device work
    # moe passes the check (and reaches the layer build)
    opts = mdl.ModelOptions(mtp_lanes=True, live=4, v2_dead_rows="moe")
    try:
        mtp_v2.MtpV2Model(None, None, options=opts)
    except (
        Exception
    ) as e:  # the fake Qwen4Model leaves the model half-built: any later error is fine, a gate-rows refusal is not
        assert "v2_dead_rows='ple'" not in str(e)
    assert built == [1]


@pytest.mark.parametrize(
    "mode, B, flag, warns",
    [
        ("off", 4, "1", True),  # dead rows route junk through the MoE: one warning line, no error
        ("off", 16, "1", False),  # B = 16: no dead rows
        ("off", 4, None, False),  # flag off
        ("moe", 4, "1", False),
    ],
)
def test_gate_rows_warns_for_off_dead_rows(monkeypatch, caplog, mode, B, flag, warns):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2

    monkeypatch.delenv("QWEN4_HC_GATE_ROWS", raising=False)
    if flag is not None:
        monkeypatch.setenv("QWEN4_HC_GATE_ROWS", flag)
    with caplog.at_level("WARNING", logger=mtp_v2.logger.name):
        mtp_v2.check_gate_rows(mode, B)  # never raises for off
        mtp_v2.check_gate_rows(mode, B, warn=False)  # the V2Ctx backstop is silent
    msgs = [r.getMessage() for r in caplog.records if "QWEN4_HC_GATE_ROWS" in r.getMessage()]
    assert len(msgs) == (1 if warns else 0)
    if warns:
        assert "v2_dead_rows='off'" in msgs[0] and "perf only" in msgs[0] and "\n" not in msgs[0]
