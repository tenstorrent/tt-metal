# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K7 (B-generality): the ONE pair-split rule of the MTP lanes layout (``bconfig.pair_users``) and the B = 1 plumb.  Host only (mock cluster descriptor).

Before: ``mtp_pair_users or B // 2`` in three places.  B = 1 gave h = 0 (users_of_pair empty on both pairs: nobody is served, nothing raised), odd B dropped user B - 1 the same way.

Run (never without --noconftest): env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -p no:cacheprovider tests/test_pair_users_no_device.py
"""
import os
import re
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import pair_users
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import lane_perm_matrix, lane_positions, lane_row, users_of_pair

PKG = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _restore_environ():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_even_b_default_is_the_old_formula_bit_for_bit():
    for B in (2, 4, 6, 8, 10, 12, 14, 16):
        assert pair_users(B) == B // 2 == pair_users(B, None) == pair_users(B, 0)


@pytest.mark.parametrize("B", [1, 3, 5, 7, 9, 15])
def test_b1_and_odd_b_need_an_explicit_value(B):
    with pytest.raises(ValueError, match=rf"pass mtp_pair_users = {-(-B // 2)}"):  # allow-pytest.raises: noconftest
        pair_users(B)
    assert pair_users(B, -(-B // 2)) == -(-B // 2)


def test_explicit_value_must_cover_every_user():
    assert pair_users(1, 1) == 1 and pair_users(2, 1) == 1 and pair_users(3, 2) == 2 and pair_users(4, 8) == 8
    for B, h in ((4, 1), (3, 1), (5, 2), (16, 7)):
        with pytest.raises(ValueError, match="users would be dropped"):  # allow-pytest.raises: noconftest
            pair_users(B, h)


@pytest.mark.parametrize("B", range(1, 17))
def test_every_live_user_is_served_by_exactly_one_pair(B):
    h = pair_users(B, -(-B // 2) if B % 2 else None)
    served = users_of_pair(0, B, h) + users_of_pair(1, B, h)
    assert sorted(served) == list(range(B))
    for canonical in (
        False,
        True,
    ):  # the lane maps are partial permutations: every live (user, row) has exactly one lane, no lane has two
        rows = {}
        for pair in (0, 1):
            P = lane_perm_matrix(B, h, pair, canonical=canonical)
            assert P.sum().item() == 2 * len(users_of_pair(pair, B, h))
            assert (P.sum(0) <= 1).all() and (P.sum(1) <= 1).all()
            rows[pair] = set(torch.nonzero(P.sum(1)).flatten().tolist())
        if not canonical:
            assert not rows[0] & rows[1]


def test_b1_pair1_runs_dead_lanes_and_user0_owns_rows_0_and_1():
    B, h = 1, pair_users(1, 1)
    assert users_of_pair(0, B, h) == [0] and users_of_pair(1, B, h) == []
    P1 = lane_perm_matrix(B, h, 1, canonical=True)
    assert not P1.any()  # pair 1 feeds all-zero lane rows and its partial permutes back to exactly zero
    P0 = lane_perm_matrix(B, h, 0, canonical=True)
    assert [P0[lane_row(0, 0, r, canonical=True), 0 + r * B].item() for r in (0, 1)] == [1, 1]
    lp = lane_positions([7], B, h)
    assert lp[lane_row(0, 0, 0)] == 7 and lp[lane_row(0, 0, 1)] == 8 and sum(lp) == 15  # every other lane at position 0


def test_model_options_refuse_the_silent_drop_at_construction():
    with pytest.raises(ValueError, match="no balanced split"):  # allow-pytest.raises: noconftest
        M.ModelOptions(live=1, mtp_lanes=True)
    with pytest.raises(ValueError, match="no balanced split"):  # allow-pytest.raises: noconftest
        M.ModelOptions(live=3, mtp_lanes=True)
    with pytest.raises(ValueError, match="users would be dropped"):  # allow-pytest.raises: noconftest
        M.ModelOptions(live=4, mtp_lanes=True, mtp_pair_users=1)
    for live, pu in ((1, 1), (2, None), (3, 2), (4, None), (8, None), (16, None), (2, 1)):
        assert M.ModelOptions(live=live, mtp_lanes=True, mtp_pair_users=pu).live == live
    assert M.ModelOptions(live=1).live == 1  # plain decode at B = 1 is untouched (pair 0 takes all)
    assert M.ModelOptions(live=3, mtp_pair_users=2).live == 3


def test_no_copy_of_the_old_formula_is_left():
    """Every lanes-mode site goes through ``bconfig.pair_users`` (the three copies and the harness mapping)."""
    for rel in ("ttnn/mtp_v2.py", "ttnn/mtp_vk.py", "ttnn/model_build.py"):
        src = (PKG / rel).read_text()
        assert not re.search(r"mtp_pair_users or [Bb]\b|pu or b\.opts\.live // 2|pair_users or B // 2", src), rel
        assert "pair_users(" in src, rel
    ring = (PKG / "tests/perf/mtp/run_mtp_ring.py").read_text()
    assert "--pair-users" in ring and "mtp_pair_users=a.pair_users" in ring and "a.pair_users = 0" not in ring
    assert "a.live // 2" not in ring and "h = B // 2" not in ring
    assert "h = B // 2" not in (PKG / "tests/perf/mtp/run_mtp_v2.py").read_text()
