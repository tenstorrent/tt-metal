# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only unit tests for test_decode_model.py's golden step comparison helpers (no device, no mesh)."""

from __future__ import annotations

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.reference import hf_harness

VOCAB = 64


def _logit_row(top_id: int, runner_id: int, top_val: float, margin: float, base: float = 0.0) -> torch.Tensor:
    row = torch.full((VOCAB,), base, dtype=torch.float32)
    row[runner_id] = top_val - margin
    row[top_id] = top_val
    return row


def _make_golden(specs):
    """Build a synthetic golden dict from [(full_id, cached_id, margin), ...]."""
    logits = []
    cached = []
    for full_id, cached_id, margin in specs:
        runner = cached_id if cached_id != full_id else (full_id + 1) % VOCAB
        logits.append(_logit_row(full_id, runner, top_val=18.0, margin=margin))
        cached.append(cached_id)
    return {
        "logits": torch.stack(logits),
        "cached_logits_argmax": torch.tensor(cached, dtype=torch.long),
    }


def _capture_logs(fn):
    lines = []
    hid = logger.add(lambda msg: lines.append(str(msg)), format="{message}")
    try:
        res = fn()
    finally:
        logger.remove(hid)
    return res, "\n".join(lines)


def test_golden_cached_vs_full_near_tie_reported_and_passes():
    """Step 5 has cached != full with top-1 margin 0.299 (< 0.5, matching official L78 P1022 step 5):
    device picking the full-pass token is reported as a near tie, excluded from wrong, and passes ctl_tokens."""
    # Steps 0..4 agree; step 5 has full=10, cached=20, margin=0.299 (< 0.5).
    g = _make_golden([(1, 1, 1.0), (2, 2, 0.8), (3, 3, 0.35), (4, 4, 1.1), (5, 5, 1.3), (10, 20, 0.299)])
    # Host control matches cached on all 6 steps (including step 5 -> 20).
    control = torch.stack(
        [
            _logit_row(1, 2, 18.0, 1.0),
            _logit_row(2, 3, 18.0, 0.8),
            _logit_row(3, 4, 18.0, 0.35),
            _logit_row(4, 5, 18.0, 1.1),
            _logit_row(5, 6, 18.0, 1.3),
            _logit_row(20, 10, 18.0, 0.2),
        ]
    )

    rows = [0, 1, 2, 3]
    table = []
    for j in range(6):
        # Device picks full-pass token (10) on step 5 across all 4 rows, cached on steps 0..4.
        dev_logits = g["logits"][j].unsqueeze(0).repeat(8, 1)
        got = [int(dev_logits[r].argmax()) for r in range(8)]
        TD.compare_step_logits(dev_logits, g, j, got, rows, table, control=control)

    step5 = [t for t in table if t["step"] == 5]
    assert len(step5) == 4
    assert all(t["want"] == 20 and t["full_want"] == 10 and t["token"] == 10 for t in step5)
    assert all(
        t["tie_gap"] == pytest.approx(0.299, abs=1e-5) and t["margin"] == pytest.approx(0.299, abs=1e-5) for t in step5
    )
    assert all(t["golden_near_tie"] and TD.golden_near_tie(t) and TD.token_matches_golden(t) for t in step5)
    assert all(TD.token_matches_control(t) for t in step5)

    wrong, text = _capture_logs(lambda: TD.summarise(table, "p1022"))
    assert wrong == []
    assert "cached-vs-full near ties" in text
    assert "(5, 20, 10, 0.299)" in text
    assert "(5, 0, 20, 10, 0.299," in text
    assert "+ 4 golden cached-vs-full near ties" in text
    assert "the device's token = the control's on 20 of 24 (+ 4 on a golden near tie)" in text

    found = TD.numbers(table)
    assert found["ctl_tokens"] == 24 and found["rows_same"] == 6
    TD.check_gates(found, {"gold_min": 0.99, "ctl_min": 0.99, "ctl_tokens": 24, "rows_same": 6}, "p1022")


def test_golden_cached_vs_full_near_tie_device_picks_cached_or_unrelated():
    """On a golden cached-vs-full near tie: device picking cached also passes (and the tie is still logged);
    device picking an unrelated 3rd token STILL fails as wrong and fails ctl_tokens."""
    g = _make_golden([(10, 20, 0.299)])
    control = torch.stack([_logit_row(10, 20, 18.0, 0.25)])

    # Case 1: device picks cached token (20) while control picked full token (10) -> passes
    table_cached = []
    dev_cached = _logit_row(20, 10, 18.0, 0.15).unsqueeze(0).repeat(8, 1)
    TD.compare_step_logits(dev_cached, g, 0, [20] * 8, [0, 1], table_cached, control=control)
    wrong, text = _capture_logs(lambda: TD.summarise(table_cached, "cached_pick"))
    assert wrong == [] and "cached-vs-full near ties" in text
    assert TD.numbers(table_cached)["ctl_tokens"] == 2

    # Case 2: device picks a 3rd unrelated token (35) -> NOT excused as near tie
    table_bad = []
    dev_bad = _logit_row(35, 10, 18.0, 0.5).unsqueeze(0).repeat(8, 1)
    TD.compare_step_logits(dev_bad, g, 0, [35] * 8, [0, 1], table_bad, control=control)
    assert all(TD.golden_near_tie(t) and not TD.token_matches_golden(t) for t in table_bad)
    wrong_bad, _ = _capture_logs(lambda: TD.summarise(table_bad, "bad_pick"))
    assert len(wrong_bad) == 2
    found_bad = TD.numbers(table_bad)
    assert found_bad["ctl_tokens"] == 0
    with pytest.raises(AssertionError, match="ctl_tokens 0 < 2"):  # allow-pytest.raises: host check
        TD.check_gates(found_bad, {"ctl_tokens": 2}, "bad_pick")


@pytest.mark.parametrize("margin", (0.5, 0.65))
def test_margin_at_or_above_threshold_is_not_a_near_tie(margin):
    """Cached != full with top-1 margin >= 0.5 logit is NOT a near tie and still fails."""
    g = _make_golden([(10, 20, margin)])
    control = torch.stack([_logit_row(20, 10, 18.0, 0.8)])
    dev = g["logits"][0].unsqueeze(0).repeat(8, 1)
    table = []
    TD.compare_step_logits(dev, g, 0, [10] * 8, [0, 1], table, control=control)
    assert all(not t["golden_near_tie"] and not TD.golden_near_tie(t) for t in table)
    assert all(not TD.token_matches_golden(t) and not TD.token_matches_control(t) for t in table)
    wrong, text = _capture_logs(lambda: TD.summarise(table, "not_tie"))
    assert len(wrong) == 2 and "cached-vs-full near ties" not in text
    assert TD.numbers(table)["ctl_tokens"] == 0


def test_cached_and_full_agree_tight_margin_still_flagged_as_wrong():
    """When the golden's cached and full-pass tokens AGREE (even with margin < 0.5), a differing device token
    is still reported in wrong (existing behavior unchanged)."""
    g = _make_golden([(10, 10, 0.2)])
    dev = _logit_row(11, 10, 18.0, 0.1).unsqueeze(0).repeat(8, 1)
    table = []
    TD.compare_step_logits(dev, g, 0, [11] * 8, [0], table, control=None)
    assert not TD.golden_near_tie(table[0]) and not TD.token_matches_golden(table[0])
    wrong, text = _capture_logs(lambda: TD.summarise(table, "agree_tight"))
    assert len(wrong) == 1 and "cached-vs-full near ties" not in text


def test_legacy_table_entries_without_full_want_stay_compatible():
    """Hand-built table entries without ``full_want`` behave identically to before."""
    entry = dict(
        step=0,
        row=0,
        pcc=0.99,
        token=6,
        want=5,
        margin=0.1,
        dev_margin=0.1,
        rank=1,
        ctl_token=5,
        ctl_pcc=0.99,
    )
    assert not TD.golden_near_tie(entry)
    assert not TD.token_matches_golden(entry)
    assert not TD.token_matches_control(entry)
    assert len(TD.summarise([entry], "legacy")) == 1
    assert TD.numbers([entry])["ctl_tokens"] == 0


def test_far_cached_token_with_close_top2_is_not_a_near_tie():
    """Cached token at rank >= 3 far below full-pass pick (6 logits) with an unrelated top-2 within 0.5:
    matches hf_harness.decode_gate (NOT a near tie), stays in wrong, and does not count in ctl_tokens."""
    gl = torch.zeros(VOCAB, dtype=torch.float32)
    gl[10] = 18.0  # full-pass top-1
    gl[11] = 17.9  # unrelated runner-up within 0.1 logit
    gl[20] = 12.0  # cached pick, 6.0 logits below top-1
    g = {"logits": gl[None], "cached_logits_argmax": torch.tensor([20], dtype=torch.long)}

    passed, _ = hf_harness.decode_gate(g)
    assert not passed

    # Case 1: device picks full-pass token (10), control picks cached (20) -> NOT excused
    table1 = []
    dev1 = gl[None].repeat(8, 1)
    ctl1 = _logit_row(20, 10, 18.0, 1.0)[None]
    TD.compare_step_logits(dev1, g, 0, [10] * 8, [0], table1, control=ctl1)
    e1 = table1[0]
    assert e1["margin"] == pytest.approx(0.1, abs=1e-5)
    assert e1["tie_gap"] == pytest.approx(6.0, abs=1e-5)
    assert e1["golden_near_tie"] is False
    assert not TD.golden_near_tie(e1)
    assert not TD.token_matches_golden(e1)
    assert not TD.token_matches_control(e1)
    wrong1, text1 = _capture_logs(lambda: TD.summarise(table1, "far_cached_1"))
    assert len(wrong1) == 1 and "cached-vs-full near ties" not in text1
    assert TD.numbers(table1)["ctl_tokens"] == 0

    # Case 2: device picks cached (20), control picks full-pass (10) -> ctl mismatch is NOT excused
    table2 = []
    dev2 = _logit_row(20, 10, 18.0, 1.0)[None].repeat(8, 1)
    ctl2 = gl[None]
    TD.compare_step_logits(dev2, g, 0, [20] * 8, [0], table2, control=ctl2)
    e2 = table2[0]
    assert e2["golden_near_tie"] is False
    assert TD.token_matches_golden(e2)
    assert not TD.token_matches_control(e2)
    assert TD.numbers(table2)["ctl_tokens"] == 0
