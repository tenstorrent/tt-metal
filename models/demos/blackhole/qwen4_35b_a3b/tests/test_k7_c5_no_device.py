# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-V (D-796), CPU only: the C5 chip cell (B = 8 K = 7 MoE as two 32-row halves): route cutter, readout, window script.
Mock env, host only:  nice -n 19 taskset -c 4-7 python -m pytest -q -p no:cacheprovider <this file>
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

PERF = Path(__file__).parent / "perf" / "moeblock"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, PERF / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- MoE: C5 cutter + readout
def test_cut_route_halves_are_the_two_tiles_of_the_same_round(expect_error):
    cut = _load("km_cut_route")
    rng = np.random.default_rng(0)
    U, T, L, B, W = 8, 40, 2, 8, 8
    ids = rng.integers(0, 256, (U, T, L, 8)).astype(np.int16)
    n = np.full(U, T)
    h0, h1, al, bl = (cut.cut(ids, n, [20, 24], B, W, p) for p in ("half0", "half1", "all", "blocks"))
    nwin = T // W
    assert al[20].shape == (nwin, 64, 8) and h0[20].shape == (nwin, 32, 8) and bl[24].shape == (nwin * 8, 8, 8)
    for w in range(nwin):
        for j in range(W):
            for u in range(B):
                want = torch.from_numpy(ids[u, w * W + j, 0])
                assert torch.equal(al[20][w, j * B + u], want)  # compact row j B + u
                half = h0 if j < 4 else h1
                assert torch.equal(half[20][w, (j % 4) * B + u], want)
                assert torch.equal(bl[20][w * 8 + j, u], want)  # block m = round group j
    assert torch.equal(torch.cat([h0[24], h1[24]], 1), al[24])
    with expect_error(ValueError, "."):
        cut.cut(ids, n, [20, 24], B, W, "half2")


def _exit_code(fn, *a):
    try:
        fn(*a)
    except SystemExit as e:  # the readouts end in SystemExit(rc)
        return e.code
    raise AssertionError("no SystemExit")


def _c5_rows(path, tag, us_by_case):
    with open(path, "w") as f:
        for i, (a, us) in enumerate(us_by_case):
            f.write(
                json.dumps(
                    dict(
                        rows=32,
                        ev="cmm_pcc",
                        case=f"real{i}_c{i % 4}",
                        active=a,
                        gate_up_us=dict(median=us * 0.7),
                        down_us=dict(median=us * 0.3),
                    )
                )
                + "\n"
            )
        f.write(
            json.dumps(
                dict(
                    rows=32,
                    ev="cmm_pcc",
                    case="edge_same8",
                    active=8,
                    gate_up_us=dict(median=1.0),
                    down_us=dict(median=1.0),
                )
            )
            + "\n"
        )


@pytest.mark.parametrize(
    "per_half,rc,verdict", ((120.0, 0, "CALL_TWICE"), (155.0, 10, "CONDITIONAL"), (185.0, 12, "WEIGHT_REUSE"))
)
def test_c5_readout_verdicts(tmp_path, capsys, per_half, rc, verdict):
    km = _load("km_model")
    h0, h1, st, k8 = (str(tmp_path / n) for n in ("h0", "h1", "st", "k8"))
    _c5_rows(h0, "h0", [(27, per_half)] * 6)
    _c5_rows(h1, "h1", [(26, per_half)] * 6)
    _c5_rows(k8, "k8", [(13, 20.0)] * 6)
    open(st, "w").write(
        "\n".join(json.dumps(dict(ev="wide_op", W=4, us=u, A=27)) for u in (160.0, 164.0))
        + "\n"
        + json.dumps(dict(ev="wide_op", W=8, us=1.0))
        + "\n"
    )
    assert _exit_code(km.c5_readout, h0, h1, st, k8) == rc
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == verdict and out["cases"] == 6  # the edge case is not a round
    assert out["rg32_x2_us_per_layer"] == pytest.approx(2 * per_half)
    assert out["stock_x2_us_per_layer"] == pytest.approx(324.0) and out["k2a8_x8_us_per_layer"] == pytest.approx(160.0)
    assert out["rg32_x2_ms_per_round"] == pytest.approx(2 * per_half * 39 / 1000, abs=1e-3)


def test_c5_readout_needs_paired_data(tmp_path, capsys):
    km = _load("km_model")
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    _c5_rows(a, "a", [(27, 100.0)] * 5)
    open(b, "w").write("")
    assert _exit_code(km.c5_readout, a, b) == 3


def test_c5_window_script_is_not_run_and_has_the_cells():
    s = (PERF / "km_c5_window.sh").read_text()
    for needle in (
        "NOT RUN",
        "c5h0",
        "c5h1",
        "c5k8",
        "c5stockA",
        "c5stockB",
        "km_model.py c5",
        "chips.sh run",
        "taskset -c 0-3",
        "load1",
    ):
        assert needle in s, needle
    assert "sim.sh" not in s.replace("never combine", "")  # the chip cell never mixes with the simulator
