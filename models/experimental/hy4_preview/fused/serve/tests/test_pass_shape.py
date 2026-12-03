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
    table = PS.MEASURED[PS.DEFAULT_FORM]
    for key, (rows, convs, ms, steps) in table.items():
        assert abs(shape.pass_ms(rows, convs, steps) - ms) <= shape.residual_ms + 1e-6, key
    # the plane is a description of the table: within 5 % of every measured layout
    assert shape.residual_ms <= 0.05 * min(row[2] for row in table.values())
    assert PS.table_ms((4,)) == table["4"][2]


def test_the_shape_line_s_tables_stay_selectable():
    """The job g50w_sh_cost_L78: the trunk as it was ("before") and HY4_ATTN_LIVE + HY4_DM_TAIL_SPLIT ("after")."""
    after, before = PS.MEASURED["after"], PS.MEASURED["before"]
    shape = PS.shape_of("after")
    assert shape == PS.AFTER and PS.shape_of("before") == PS.BEFORE
    for key, (rows, convs, ms, steps) in after.items():
        assert abs(shape.pass_ms(rows, convs, steps) - ms) <= shape.residual_ms + 1e-6, key
    # the changes against the trunk as it was, layout by layout: never more than 0.2 ms dearer (8 rows in blocks
    # that run the draft steps pay the two extra trace boundaries and the hand-over words: + 0.13 ms measured), and a
    # pass of at most 4 rows in use at least 1.3 ms cheaper
    for key, row in after.items():
        if key in before:
            assert row[2] <= before[key][2] + 0.2, (key, row[2], before[key][2])
            if row[0] <= 4:
                assert row[2] <= before[key][2] - 1.3, (key, row[2], before[key][2])
    # the figures of record
    assert PS.table_ms((2,), "after") == 26.418 and PS.table_ms((4,), "after") == 29.872
    assert PS.table_ms((1,) * 8, "after") == 33.477
    assert PS.table_ms((2,), "before") == 29.476 and PS.table_ms((4,), "before") == 31.242
    assert PS.BEFORE.row_ms == pytest.approx(0.836, abs=0.01) and PS.AFTER.row_ms == pytest.approx(1.18, abs=0.01)
    assert PS.BEFORE.steps_ms == 0.0 and PS.AFTER.steps_ms == PS.STEPS_MS


def test_forms_by_switches():
    assert PS.form_for(True, True, 0) == "after"
    assert PS.form_for(True, False, 2) is None  # (not measured: the default plane)
    assert PS.from_env({"HY4_ATTN_LIVE": "1", "HY4_DM_TAIL_SPLIT": "1"}) == PS.AFTER
    assert PS.from_env({"HY4_ATTN_LIVE": "1", "HY4_LINK2": "1"}) == PS.DEFAULT
    if not PS.MEASURED["all3"]:
        assert PS.DEFAULT_FORM == "after" and PS.form_for(False, False, 0) == "before"
        pytest.skip("the three-switch table is not in this tree yet")
    # the second job of record (g50k_cost_L78): the later job's table for switches both jobs measured
    assert PS.DEFAULT_FORM == "all3" and PS.form_for(True, True, 2) == "all3"
    assert PS.form_for(False, False, 0) == "off" and PS.form_for(False, False, 2) == "link"
    assert PS.from_env({}) == PS.shape_of("off") and PS.from_env({"HY4_LINK2": "2"}) == PS.shape_of("link")
    env3 = {"HY4_ATTN_LIVE": "1", "HY4_DM_TAIL_SPLIT": "1", "HY4_LINK2": "2"}
    assert PS.from_env(env3) == PS.DEFAULT and PS.DEFAULT.steps_ms == PS.STEPS_MS_ALL3
    off, link, all3 = PS.MEASURED["off"], PS.MEASURED["link"], PS.MEASURED["all3"]
    assert set(off) == set(link) == set(all3) == set(PS.MEASURED["after"])
    for key in off:
        # the second link alone: every layout cheaper; all three: never dearer than the link alone by more than the
        # split tail's two trace boundaries, and cheaper than every switch off in every layout
        assert link[key][2] < off[key][2], key
        assert all3[key][2] <= link[key][2] + 0.2, key
        assert all3[key][2] < off[key][2], key
        assert all3[key][3] == (max(int(w) for w in key.split("+")) > 2) and off[key][3] and link[key][3], key
    # the figures of record (ms of the device, 78 layers, default ring): one block of 4 rows, 8 x 1, one block of 2
    assert [PS.table_ms((4,), f) for f in ("off", "link", "all3")] == [31.245, 29.494, 28.93]
    assert [PS.table_ms((1,) * 8, f) for f in ("off", "link", "all3")] == [34.586, 32.808, 31.696]
    assert [PS.table_ms((2,), f) for f in ("off", "link", "all3")] == [29.478, 27.74, 25.72]
    # the job's "off" build is the first job's "before" again (the same model on the merged trunk): within 0.01 ms
    assert all(abs(off[key][2] - PS.MEASURED["before"][key][2]) <= 0.01 for key in off)
    # the second link alone takes 1.7 to 1.9 ms off every layout; with the rows in use and the steps on demand a pass
    # of at most 4 rows whose blocks have at most two is 3.4 ms or more below every switch off
    assert all(1.7 <= off[key][2] - link[key][2] <= 1.9 for key in off)
    assert all(off[k][2] - all3[k][2] >= 3.4 for k in off if all3[k][0] <= 4 and not all3[k][3])
    # the planes: off 27.82 + 0.836 a row; link 26.08 + 0.833; all three 23.73 + 0.988 (+ 1.176 when the steps run)
    assert PS.DEFAULT.row_ms == pytest.approx(0.988, abs=0.01) and PS.DEFAULT.base_ms == pytest.approx(23.73, abs=0.02)
    assert PS.shape_of("link").row_ms == pytest.approx(0.833, abs=0.01)
    assert PS.shape_of("link").base_ms == pytest.approx(26.08, abs=0.02)


def test_context_term():
    assert PS.context_ms(PS.TABLE_CONTEXT) == 0.0
    assert PS.context_ms(535_958) == pytest.approx(0.435, abs=0.01)  # (21 layers x 21.6 us measured: 0.45 ms)
    assert -0.1 < PS.context_ms(16_384) < 0.0
