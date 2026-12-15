# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-724): the host timing model (tests/perf/wide/host_feed_model.py): upload counts of the three feed modes, the model reproduces the silicon BEFORE numbers in off mode, never predicts a phase above its before
value, and keeps its numbers inside the documented envelope."""
import json

import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.wide import host_feed_model as M


@pytest.mark.parametrize("w", M.WIDTHS)
def test_upload_counts(w):
    old = M.uploads("off", w)
    assert old == M.uploads("host", w)  # host mode: the same writes
    assert old["ple_rows"] == w and old["accept_masks"] == 2 + (w - 1) and old["ple_taps"] == len(M.WF.ring_taps(w)) + 1
    assert M.uploads("dev", w) == dict(
        ple_rows=1, ple_taps=1, accept_masks=3
    )  # W-independent: compact rows, slot row, adv x 3


def test_off_mode_is_the_silicon_before():
    for w in M.WIDTHS:
        assert M.model(w, "off") == M.SILICON[w]


@pytest.mark.parametrize("w", M.WIDTHS)
def test_no_phase_gets_slower(w):
    for mode in ("host", "dev"):
        after = M.model(w, mode)
        for ph in M.PHASES:
            assert after[ph] <= M.SILICON[w][ph] + 1e-9, (mode, w, ph)
    assert M.total(M.model(w, "dev")) < M.total(M.model(w, "host")) < M.total(M.model(w, "off"))


def test_envelope():
    res = M.report()
    assert res["dev"]["slope_ms_per_row"] <= 0.05  # the coordinator's slope target
    assert res["dev"]["total"][8] < 1.0 < res["off"]["total"][8]  # ~0.85 vs ~2.07 ms (model, +-0.1)
    assert res["dev"]["device"]["round_ops"] == 25 and res["dev"]["device"]["commit_ops"] == 14
    assert res["off"]["device"]["round_ops"] == 0
    assert "TOTAL" in M.table(res)
    json.dumps(res)
