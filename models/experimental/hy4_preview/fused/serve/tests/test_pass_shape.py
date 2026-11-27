# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only: fused/serve/pass_shape.py (the decode pass by its rows in use and conversations, for the row rule).

    python -m pytest models/experimental/hy4_preview/fused/serve/tests/test_pass_shape.py
"""

import pytest

from models.experimental.hy4_preview.fused.serve import pass_shape as PS


def test_fit_recovers_a_plane():
    truth = PS.PassShape(20.0, 0.9, 0.6, steps_ms=1.1)
    table = []
    for widths in ((1,), (2,), (4,), (1, 1), (2, 2), (4, 2), (4, 4), (1,) * 8, (2, 1, 1), (3, 3)):
        steps = max(widths) > 2
        table.append((sum(widths), len(widths), truth.pass_ms(sum(widths), len(widths), steps), steps))
    got = PS.fit(table, steps_ms=1.1)
    assert got.base_ms == pytest.approx(20.0, abs=1e-3)
    assert got.row_ms == pytest.approx(0.9, abs=1e-3)
    assert got.conv_ms == pytest.approx(0.6, abs=1e-3)
    assert got.residual_ms < 1e-3
    assert got.pass_ms(4, 2) == pytest.approx(20.0 + 3.6 + 1.2)  # (two blocks of two: no steps)
    assert got.pass_ms(4, 1) == pytest.approx(20.0 + 3.6 + 0.6 + 1.1)  # (one block of four: the steps run)


def test_expected_tokens_and_rule():
    assert PS.expected_tokens(1) == 1.0
    assert PS.expected_tokens(4) == pytest.approx(1 + 0.65 + 0.37 + 0.18)
    free = PS.PassShape(30.0, 0.0, 0.0)  # a pass that costs the same whatever is in it: every row is taken
    assert PS.best_widths(2, shape=free)[0] == (4, 4)
    assert PS.best_widths(3, shape=free)[0] == (3, 3, 2)
    dear = PS.PassShape(1.0, 10.0, 0.0)  # a row costs far more than it commits: one row each
    assert PS.best_widths(3, shape=dear)[0] == (1, 1, 1)
    # a row at 1 ms on a 20 ms pass: one conversation alone takes four rows (2.2 tokens / 24 ms against 1.65 / 22);
    # if the draft steps a block of more than two rows needs cost 8 ms, it stays at two (2.2 / 32 against 1.65 / 22)
    assert PS.best_widths(1, shape=PS.PassShape(20.0, 1.0, 0.0))[0] == (4,)
    assert PS.best_widths(1, shape=PS.PassShape(20.0, 1.0, 0.0, steps_ms=8.0))[0] == (2,)


def test_cost_closure_is_the_rule_s_argument():
    shape = PS.PassShape(20.0, 0.9, 0.6, host_ms=5.0)
    cost = shape.cost(conversations=3)
    assert cost(3) == pytest.approx(1e-3 * (5 + 20 + 2.7 + 1.8))
    assert cost(5) - cost(4) == pytest.approx(0.9e-3)  # (a row's price)
    stepped = PS.PassShape(20.0, 0.9, 0.6, steps_ms=1.1).cost(conversations=3)
    assert stepped(7) - stepped(6) == pytest.approx(2.0e-3)  # (above 2 rows a conversation the steps run: their price)


def test_default_is_consistent_with_its_table():
    shape = PS.DEFAULT
    assert shape.base_ms > 0 and shape.row_ms >= 0
    after = PS.MEASURED.get("after")
    if not after:
        pytest.skip("no measured table in this tree yet")
    for key, (rows, convs, ms, steps) in after.items():
        assert abs(shape.pass_ms(rows, convs, steps) - ms) <= shape.residual_ms + 1e-6, key
    # the plane is a description of the table: within 5 % of every measured layout
    assert shape.residual_ms <= 0.05 * min(row[2] for row in after.values())
    # the changes against the trunk as it was, layout by layout: never more than 0.2 ms dearer (8 rows in blocks
    # that run the draft steps pay the two extra trace boundaries and the hand-over words: + 0.13 ms measured), and a
    # pass of at most 4 rows in use at least 1.3 ms cheaper
    before = PS.MEASURED.get("before", {})
    for key, row in after.items():
        if key in before:
            assert row[2] <= before[key][2] + 0.2, (key, row[2], before[key][2])
            if row[0] <= 4:
                assert row[2] <= before[key][2] - 1.3, (key, row[2], before[key][2])
    # the figures of record
    assert PS.table_ms((2,)) == 26.418 and PS.table_ms((4,)) == 29.872 and PS.table_ms((1,) * 8) == 33.477
    assert PS.table_ms((2,), "before") == 29.476 and PS.table_ms((4,), "before") == 31.242
    assert PS.BEFORE.row_ms == pytest.approx(0.836, abs=0.01) and shape.row_ms == pytest.approx(1.18, abs=0.01)


def test_context_term():
    assert PS.context_ms(PS.TABLE_CONTEXT) == 0.0
    assert PS.context_ms(535_958) == pytest.approx(0.435, abs=0.01)  # (21 layers x 21.6 us measured: 0.45 ms)
    assert -0.1 < PS.context_ms(16_384) < 0.0
