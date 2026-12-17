# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-720): ``dfl/wide_plan.py`` (host arithmetic of the W-row round) against the shipped k <= 3 helpers it generalises, the frozen ``iface``, and the option / env seams it feeds (``model.py``,
``paged_kv.py``, ``model_build.py``).  No device.  Flag OFF = the production values, byte for byte."""
import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import model, mtp_k, mtp_v2, mtp_vk, qsa_wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP


# ---- flags ---------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "env,want",
    [
        ({}, None),
        ({"QWEN4_WIDE": ""}, None),
        ({"QWEN4_WIDE": "8"}, 8),
        ({"QWEN4_WIDE": "4"}, 4),
        ({"QWEN4_DFL_K": "7"}, 8),
        ({"QWEN4_DFL_K": "3"}, 4),
        ({"QWEN4_DFL_K": "1"}, None),  # K = 1 is today's width-2 round
        ({"QWEN4_DFL_K": "1", "QWEN4_DFL_DRAFTER": "0"}, None),
        ({"QWEN4_DFL_K": "1", "QWEN4_DFL_DRAFTER": "1"}, 2),  # D-792: the drafter-fed W = 2 round (B = 16)
        ({"QWEN4_DFL_DRAFTER": "1"}, None),
        ({"QWEN4_WIDE": "2", "QWEN4_DFL_K": "1", "QWEN4_DFL_DRAFTER": "1"}, 2),
        ({"QWEN4_DFL_K": "0"}, None),
        ({"QWEN4_DFL_K": ""}, None),
        ({"QWEN4_WIDE": "6", "QWEN4_DFL_K": "5"}, 6),
        (
            {"QWEN4_DFL_K": "2"},
            3,
        ),  # not a compile target: refused when the model is built (check_served / apply_env), not at import
        ({"QWEN4_WIDE": "8", "QWEN4_DFL_K": "1"}, 8),
    ],
)
def test_width_from_env(env, want):
    assert WP.width_from_env(env) == want
    assert WP.active(env) == (want is not None)


@pytest.mark.parametrize(
    "env,match",
    [
        ({"QWEN4_WIDE": "8", "QWEN4_DFL_K": "5"}, "disagree"),
        ({"QWEN4_WIDE": "7"}, "W must be one of"),
        ({"QWEN4_DFL_K": "x"}, "integer"),
        ({"QWEN4_DFL_K": "-1"}, "integer"),
    ],
)
def test_width_from_env_refusals(env, match, expect_error):
    with expect_error(ValueError, match=match):
        WP.width_from_env(env)


def test_default_mtp_k_and_check(expect_error):
    assert WP.default_mtp_k({}) == 1 and WP.default_mtp_k({"QWEN4_MTP_K": "3"}) == 3
    assert WP.default_mtp_k({"QWEN4_WIDE": "8"}) == 7 and WP.default_mtp_k({"QWEN4_DFL_K": "5"}) == 5
    assert (
        WP.default_mtp_k({"QWEN4_WIDE": "8", "QWEN4_MTP_K": "2"}) == 2
    )  # an explicit value wins (the model refuses the mismatch at build)
    for k in (1, 2, 3):
        assert WP.check_mtp_k(k, {}) == k
    assert WP.check_mtp_k(7, {"QWEN4_WIDE": "8"}) == 7
    # the production message, byte for byte, without the flag (an existing test may match it)
    try:
        WP.check_mtp_k(4, {})
    except ValueError as e:
        assert str(e) == "mtp_k (QWEN4_MTP_K) must be 1, 2 or 3, got 4"
    else:
        raise AssertionError("expected a ValueError")
    with expect_error(ValueError, match="W - 1 = 7"):
        WP.check_mtp_k(4, {"QWEN4_WIDE": "8"})


def test_model_options_flag_off_is_production(monkeypatch):
    for n in ("QWEN4_WIDE", "QWEN4_DFL_K", "QWEN4_MTP_K", "QWEN4_PAGED_KV", "QWEN4_PAGED_IDX"):
        monkeypatch.delenv(n, raising=False)
    assert model.ModelOptions().mtp_k == 1
    try:
        model.ModelOptions(mtp_k=4)
    except ValueError as e:
        assert str(e) == "mtp_k (QWEN4_MTP_K) must be 1, 2 or 3, got 4"
    else:
        raise AssertionError("expected a ValueError")


def test_model_options_follow_the_wide_flag(monkeypatch, expect_error):
    for n in ("QWEN4_MTP_K", "QWEN4_PAGED_KV", "QWEN4_PAGED_IDX", "QWEN4_DFL_K"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("QWEN4_WIDE", "8")
    o = model.ModelOptions(live=4, mtp_lanes=True)
    assert o.mtp_k == 7
    with expect_error(ValueError, match="not a compile target"):  # B = 8 is served at W = 4 only
        model.ModelOptions(live=8, mtp_lanes=True)
    monkeypatch.setenv("QWEN4_WIDE", "4")
    assert model.ModelOptions(live=8, mtp_lanes=True).mtp_k == 3


def test_paged_extra_and_import_time_value():
    assert WP.paged_extra(2, {}) == 2
    assert WP.paged_extra(2, {"QWEN4_WIDE": "4"}) == 4 and WP.paged_extra(2, {"QWEN4_DFL_K": "7"}) == 8
    assert WP.paged_extra(9, {"QWEN4_WIDE": "4"}) == 9  # the base is a floor
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv

    assert paged_kv.EXTRA >= 2


def test_moe_stream_forced_off_only_under_the_flag(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build

    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    monkeypatch.delenv("QWEN4_WIDE", raising=False)
    monkeypatch.delenv("QWEN4_DFL_K", raising=False)
    assert model_build.moe_stream_on() is True  # production: untouched
    monkeypatch.setenv("QWEN4_WIDE", "6")
    assert model_build.moe_stream_on() is False  # K-C: stream_rows refuses 24 rows (W = 6)
    assert WP.moe_stream_forced_off({"QWEN4_WIDE": "5"}) and not WP.moe_stream_forced_off({})


# ---- K2 (K-D audit F1) ----------------------------------------------------------------------------------------------------------------------------------
def test_apply_env_sets_k2_and_the_width_flag():
    env = {"QWEN4_DFL_K": "7"}
    assert WP.apply_env(env) == {"QWEN4_WIDE": "8", "QWEN4_QSA_INDEX_K2": "1"}
    assert env["QWEN4_WIDE"] == "8" and env["QWEN4_QSA_INDEX_K2"] == "1"
    assert WP.apply_env(env) == {}  # idempotent
    env = {"QWEN4_WIDE": "4"}
    assert WP.apply_env(env) == {"QWEN4_QSA_INDEX_K2": "1"}


def test_apply_env_is_a_noop_without_the_flag():
    env = {"QWEN4_QSA_INDEX_K2": "0", "FOO": "1"}
    assert WP.apply_env(env) == {} and env == {"QWEN4_QSA_INDEX_K2": "0", "FOO": "1"}
    assert WP.apply_env({"QWEN4_DFL_K": "1"}) == {}


def test_apply_env_refuses_k2_off_and_non_compile_widths(expect_error):
    with expect_error(ValueError, match="legacy index ring corrupts"):
        WP.apply_env({"QWEN4_WIDE": "8", "QWEN4_QSA_INDEX_K2": "0"})
    with expect_error(ValueError, match="compiles W in"):
        WP.apply_env({"QWEN4_DFL_K": "2"})  # W = 3


def test_check_k2_refuses_without_the_k2_program(expect_error):
    with expect_error(ValueError, match="needs QWEN4_QSA_INDEX_K2=1"):
        WP.check_k2(8, {})
    with expect_error(ValueError, match="needs QWEN4_QSA_INDEX_K2=1"):
        WP.check_k2(4, {"QWEN4_QSA_INDEX_K2": "0"})
    WP.check_k2(8, {"QWEN4_QSA_INDEX_K2": "1"})
    WP.check_k2(2, {})  # rows_per_user <= 2 never aliases the 4-slot ring
    assert qsa_wide.k2_on({"QWEN4_QSA_INDEX_K2": "1"})


def test_apply_lever_defaults_under_the_flag(monkeypatch):
    names = [n for n, _ in model.LEVER_DEFAULTS] + [
        "QWEN4_WIDE",
        "QWEN4_QSA_INDEX_K2",
        "QWEN4_DFL_K",
        "QWEN4_MTP_K",
        "QWEN4_B",
    ]
    for n in names:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("QWEN4_DFL_K", "7")
    model.apply_lever_defaults(4, v2=True, ring=True)
    import os

    assert os.environ["QWEN4_WIDE"] == "8" and os.environ["QWEN4_QSA_INDEX_K2"] == "1"
    for n in model.K1_LEVERS:  # the k = 1 round's levers are not applied to the wide round
        assert n not in os.environ, n
    assert "QWEN4_QSA_LIVE_LANES" not in os.environ  # v2 and k1 only


def test_apply_lever_defaults_flag_off_sets_the_k1_levers(monkeypatch):
    for n in [n for n, _ in model.LEVER_DEFAULTS] + ["QWEN4_WIDE", "QWEN4_QSA_INDEX_K2", "QWEN4_DFL_K", "QWEN4_MTP_K"]:
        monkeypatch.delenv(n, raising=False)
    model.apply_lever_defaults(4, v2=True, ring=True)
    import os

    assert (
        os.environ["QWEN4_GDN_COMMIT"] == "1"
        and "QWEN4_WIDE" not in os.environ
        and "QWEN4_QSA_INDEX_K2" not in os.environ
    )


# ---- row maps vs the shipped k <= 3 helpers ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("k,B", [(1, 4), (1, 8), (1, 16), (2, 4), (2, 8), (3, 4), (3, 8)])
def test_shift_matrices_equal_mtp_k(k, B):
    ups, downs, keep = WP.shift_matrices(WP.cfg_of(B, k + 1))
    rups, rdowns, rkeep = mtp_k.shift_matrices(k, B)
    assert len(ups) == len(rups) == k
    for a, b in zip(ups + downs + [keep], rups + rdowns + [rkeep]):
        assert torch.equal(a, b)


@pytest.mark.parametrize("B,W", [(4, 4), (4, 5), (4, 6), (4, 8), (8, 4)])
def test_shift_matrices_move_the_groups(B, W):
    cfg = WP.cfg_of(B, W)
    ups, downs, keep = WP.shift_matrices(cfg)
    x = torch.arange(32, dtype=torch.float32).reshape(32, 1) + 1
    for j in range(1, W):
        up = ups[j - 1] @ x
        assert torch.equal(up[:B, 0], x[j * B : (j + 1) * B, 0]) and not up[B:].any()
        back = downs[j - 1] @ up
        assert torch.equal(back[j * B : (j + 1) * B], x[j * B : (j + 1) * B]) and int(back.count_nonzero()) == B
    assert keep[:B].all() and not keep[B:].any()


@pytest.mark.parametrize("k,B", [(1, 4), (2, 4), (3, 4), (3, 8), (2, 8)])
def test_dead_fill_equals_mtp_vk(k, B):
    assert torch.equal(WP.dead_fill_matrix(WP.cfg_of(B, k + 1)), mtp_vk.dead_fill_matrix(k, B))


@pytest.mark.parametrize("B,W", [(4, 8), (8, 4)])
def test_dead_fill_is_the_identity_without_padding(B, W):
    assert torch.equal(WP.dead_fill_matrix(WP.cfg_of(B, W)), torch.eye(32))  # B W = 32: no padded row


@pytest.mark.parametrize("B,W", [(4, 5), (4, 6)])
def test_dead_fill_routes_the_padded_rows_by_row_0(B, W):
    cfg = WP.cfg_of(B, W)
    f = WP.dead_fill_matrix(cfg)
    x = torch.arange(32, dtype=torch.float32).reshape(32, 1)
    y = f @ x
    assert torch.equal(y[: cfg.rows], x[: cfg.rows]) and (y[cfg.rows :] == x[I.PAD_SOURCE_ROW]).all()


@pytest.mark.parametrize("B", [2, 4, 8])
def test_lane_perm_matches_mtp_v2_at_width_2(B):
    h = (B + 1) // 2
    for pair in (0, 1):
        for canonical in (False, True):
            want = mtp_v2.lane_perm_matrix(B, h, pair, canonical=canonical).numpy()
            assert np.array_equal(WP.lane_perm(WP.cfg_of(B, 2), pair, canonical), want), (B, pair, canonical)


@pytest.mark.parametrize("B,W", [(4, 4), (4, 5), (4, 6), (4, 8), (8, 4)])
def test_lane_perm_is_a_partial_permutation(B, W):
    cfg = WP.cfg_of(B, W)
    for canonical in (False, True):
        seen = set()
        for pair in (0, 1):
            P = WP.lane_perm(cfg, pair, canonical)
            assert set(np.unique(P)) <= {0.0, 1.0} and (P.sum(axis=1) <= 1).all() and (P.sum(axis=0) <= 1).all()
            for lane, comp in zip(*np.nonzero(P)):
                u, j = I.compact_user_row(cfg, int(comp))
                i = I.users_of_pair(cfg, pair).index(u)
                assert lane == (cfg.W * i + j if canonical else I.lane_row(cfg, pair, i, j))
                seen.add(int(comp))
        assert seen == set(range(cfg.rows))  # every live compact row feeds exactly one lane of one pair
    # the non-canonical composite is iface's own
    assert np.array_equal(WP.lane_perm(cfg, 1), I.lane_perm_matrix(cfg, 1))


# ---- PLE ---------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("W", [2, 3, 4, 5, 6, 7, 8])
def test_ple_tap_kinds_follow_iface(W):
    pos = np.array([0, 5, 8, 1000])
    plan, kinds = I.ple_tap_plan(W, pos), WP.ple_tap_kinds(W)
    for c in range(W):
        for i in range(3):
            kind, src = plan[c][i]
            assert kinds[c][i][0] == kind
            if kind == "stash":
                assert kinds[c][i][1] == src
            else:
                assert kinds[c][i][1] == i


def test_ple_stash_taps_at_width_8():
    kinds = WP.ple_tap_kinds(8)
    stash_rows = [c for c in range(8) if any(k == "stash" for k, _ in kinds[c])]
    assert stash_rows == [3, 4, 5, 6, 7]
    assert [sum(k == "stash" for k, _ in kinds[c]) for c in range(8)] == [0, 0, 0, 1, 1, 1, 2, 2]
    assert (
        kinds[3][2] == ("stash", 0)
        and kinds[6][1] == ("stash", 0)
        and kinds[7][1] == ("stash", 1)
        and kinds[7][2] == ("stash", 4)
    )
    assert (
        WP.stash_taps(8) == 7 and WP.stash_taps(4) == 1
    )  # W = 4: row 3 taps row 0 (the k = 3 special case of PleLaneRingK.tap)


def test_ple_kinds_prefix_property():
    """A narrower round runs a prefix of the calls: the kinds of row c do not depend on the width (the one-process width variants rely on it)."""
    big = WP.ple_tap_kinds(8)
    for W in (4, 5, 6):
        assert WP.ple_tap_kinds(W) == big[:W]


def test_ple_k3_special_case_is_the_w4_plan():
    k3 = mtp_k.ple_tap_plan(3, np.array([3, 4]))
    w4 = I.ple_tap_plan(4, np.array([3, 4]))
    for c in range(4):
        for i in range(3):
            assert k3[c][i][0] == w4[c][i][0]
            if k3[c][i][0] == "stash":
                assert k3[c][i][1] == w4[c][i][1]
            else:
                assert np.array_equal(k3[c][i][1], w4[c][i][1])


# ---- widths / served --------------------------------------------------------------------------------------------------------------------------------------
def test_widths_from_env(expect_error):
    assert WP.widths_from_env(8, {}) == (8,)
    assert WP.widths_from_env(8, {"QWEN4_WIDE_WIDTHS": "4,6,8"}) == (4, 6, 8)
    assert WP.widths_from_env(8, {"QWEN4_WIDE_WIDTHS": " 5 , 4,6 "}) == (
        4,
        5,
        6,
        8,
    )  # the compile width is always there, ascending
    assert WP.widths_from_env(6, {"QWEN4_WIDE_WIDTHS": "4"}) == (4, 6)
    for bad in ("2", "7", "9", "x"):
        with expect_error(ValueError):
            WP.widths_from_env(8, {"QWEN4_WIDE_WIDTHS": bad})
    with expect_error(ValueError, match="<= the compile width"):
        WP.widths_from_env(5, {"QWEN4_WIDE_WIDTHS": "8"})


@pytest.mark.parametrize("B,W", [(4, 4), (4, 5), (4, 6), (4, 8), (8, 4)])
def test_check_served_accepts_the_compile_targets(B, W):
    assert WP.check_served(B, W).rows == B * W


@pytest.mark.parametrize("B,W", [(8, 5), (8, 8), (16, 4), (4, 3), (4, 7), (2, 8)])
def test_check_served_refuses_the_rest(B, W, expect_error):
    with expect_error(ValueError):
        WP.check_served(B, W)


def test_snapshot_bytes():
    assert WP.rounds_snapshots_bytes(WP.cfg_of(4, 8)) == I.snapshot_bytes_per_chip(8, 4)
    assert 400e6 < WP.rounds_snapshots_bytes(WP.cfg_of(4, 8)) < 480e6  # 441 MB at (4, 8)
