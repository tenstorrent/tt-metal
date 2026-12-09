# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K7 (host only, no device): the decode batch geometry is defined for every B in {1, 2, 4, 8, 16, 32}.

1. B sweep: the host derivations that depend on B (``BConfig``, the pair split, the lane / shift / dead-fill matrices, the gate rows, ``ModelOptions``) hold their invariants at every B,
   and agree with each other (``BConfig.qsa_users_per_pair`` == ``bconfig.pair_users``).  The known gaps (``ar_pack`` has no B = 1 / 32, the lanes round needs B <= 16) are pinned as such.
2. Literal-constant lint: a module-level ``USERS`` / ``ROWS`` / ``TOKENS`` / ``LANES`` = <integer literal> is a hard-coded batch constant.  The ones that exist are listed (``KNOWN``); a NEW one
   fails the test (derive it from ``BConfig`` / ``ModelOptions.live`` instead, or add it to ``KNOWN`` with the reason in the review).
"""
import ast
import re
from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_rows, mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import USERS_OK, BConfig, pair_users
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import ar_pack
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gr_read import gate_params

BS = (1, 2, 4, 8, 16, 32)
LANES_BS = tuple(b for b in BS if b <= 16)  # the MTP lanes round: 2 rows per user in one 32-row carrier


def test_the_sweep_covers_every_supported_b():
    assert BS == USERS_OK


@pytest.mark.parametrize("B", BS)
@pytest.mark.parametrize("r", (1, 2))
def test_bconfig_invariants(B, r):
    if B * r > 64:
        pytest.skip("rows > 64")
    c = BConfig(B, r)
    assert (
        c.rows == B * r and c.rows <= c.padded_rows == c.tiles_m * c.rows_tile and c.dead_rows == c.padded_rows - c.rows
    )
    assert c.rows_tile in (4, 8, 16, 32) and (
        c.rows_tile == 4 or c.rows_tile // 2 < min(c.rows, 32)
    )  # the smallest tile that holds the rows
    assert 2 * c.qsa_users_per_pair >= B and c.qsa_users_per_pair == -(-B // 2)  # both pairs together hold every user
    assert 2 * c.qsa_lanes_per_pair >= c.rows and c.ids_rows >= c.rows and c.ids_rows % 32 == 0
    assert (
        c.stock_mm_tile in (16, 32)
        and c.stock_mm_tile >= c.rows_tile
        and c.pipeline_mm_tile == 32
        and c.eltwise_tile == 32
    )
    assert c.sdpa_split_k >= 1 and c.act_bytes() == c.rows_tile * c.tiles_m * 2048 * 2


def test_bconfig_cost_figures_are_monotone_in_b():
    for r in (1, 2):
        sizes = [BConfig(b, r).act_bytes() for b in BS if b * r <= 64]
        assert sizes == sorted(sizes)
    assert (
        BConfig(1).rows_tile == BConfig(2).rows_tile == BConfig(4).rows_tile == 4
    )  # B = 1 / 2 ride the B = 4 tile: same wire payload and kernels


@pytest.mark.parametrize("B", LANES_BS)
def test_bconfig_pairs_agree_with_the_pair_split_rule(B):
    h = pair_users(B, -(-B // 2) if B % 2 else None)
    assert BConfig(B, 2).qsa_users_per_pair == h


@pytest.mark.parametrize("B", LANES_BS)
def test_lanes_round_matrices(B):
    h = pair_users(B, -(-B // 2) if B % 2 else None)
    seen = []
    for pair in (0, 1):
        P = mtp_v2.lane_perm_matrix(B, h, pair)
        assert (
            set(P.unique().tolist()) <= {0.0, 1.0} and P.sum(0).max() <= 1 and P.sum(1).max() <= 1
        )  # a partial permutation
        users = mtp_v2.users_of_pair(pair, B, h)
        assert P.sum() == 2 * len(users) and all(
            mtp_v2.lane_row(pair, k, r) < 32 for k in range(len(users)) for r in range(2)
        )
        seen += users
    assert seen == list(range(B))  # every live user on exactly one pair
    lp = mtp_v2.lane_positions([100 + u for u in range(B)], B, h)
    assert len(lp) == 32 and all(
        lp[mtp_v2.lane_row(0, k, 0)] == 100 + u for k, u in enumerate(mtp_v2.users_of_pair(0, B, h))
    )
    up, dn, keep = mtp_rows.shift_matrices(B)
    x = torch.arange(32.0).reshape(32, 1)
    assert (
        torch.equal((dn @ x)[B : 2 * B], x[:B])
        and (dn @ x)[:B].abs().sum() == 0
        and torch.equal((up @ (dn @ x))[:B], x[:B])
        and keep.sum() == B
    )
    if 2 * B < 32:
        fill, down_fill = mtp_v2.dead_fill_matrices(B)
        assert torch.equal((fill @ x)[2 * B :], x[:1].expand(32 - 2 * B, 1)) and torch.equal(
            (fill @ x)[: 2 * B], x[: 2 * B]
        )
        assert mtp_v2.effective_dead_rows("moe", B) == "moe"
    else:  # B = 16: no dead rows
        assert mtp_v2.effective_dead_rows("moe", B) == "off"


@pytest.mark.parametrize("B", BS)
def test_gate_rows_cover_the_live_rows(B):
    for rows in (B, 2 * B):
        gate_r, gate_it = gate_params(rows)
        if rows <= 16:
            assert gate_r == 1 and 2 * gate_it >= rows  # the gate visits rows 0 .. 2 gate_it - 1: every live row
        else:
            assert (gate_r, gate_it) == (0, 8)  # the whole tile


@pytest.mark.parametrize("B", BS)
def test_model_options_accept_every_b_and_the_lanes_rule_is_loud(B):
    o = M.ModelOptions(live=B)
    assert o.bconfig.users == B
    if B > 16:
        return  # the lanes round needs 2 rows per user in 32 rows
    if B % 2:
        with pytest.raises(ValueError, match="no balanced split"):  # allow-pytest.raises: noconftest
            M.ModelOptions(live=B, mtp_lanes=True)
        M.ModelOptions(live=B, mtp_lanes=True, mtp_pair_users=-(-B // 2))  # B = 1: pair 1 on dead lanes
    else:
        M.ModelOptions(live=B, mtp_lanes=True)


def test_model_options_reject_the_uncovered_b():
    for B in (3, 5, 6, 12):
        with pytest.raises(ValueError, match="users must be one of"):  # allow-pytest.raises: noconftest
            M.ModelOptions(live=B).bconfig
    for B in (0, 33):
        with pytest.raises(ValueError, match="live users B must be in"):  # allow-pytest.raises: noconftest
            M.ModelOptions(live=B)


def test_known_gaps_are_pinned():
    """A gap that closes must change this test knowingly: the packed all-reduce payload has no B = 1 / 32, the lanes round no B = 32."""
    assert [b for b in BS if ar_pack.supported(b)] == [2, 4, 8, 16]
    with pytest.raises(ValueError, match="B <= 16"):  # allow-pytest.raises: noconftest
        mtp_rows.shift_matrices(32)


# ---------------------------------------------------------------------------------------------------------------- literal-constant lint
PKG = Path(__file__).resolve().parents[1]
NAME = re.compile(r"(^|_)(USERS|ROWS|TOKENS|LANES)(_|$)")
# (file relative to the package, name) -> why it is a literal today.  The B = 32 product constants predate BConfig; new ones are not welcome.
KNOWN = {
    ("gdn_dims.py", "USERS"): "B = 32 GDN state geometry (state.StateSpec derives the live rows)",
    ("ttnn/model.py", "USERS"): "ModelOptions.users: the carrier tile rows",
    ("ttnn/layer.py", "ROWS"): "carrier tile rows",
    ("ttnn/hcdense_consts.py", "ROWS"): "carrier tile rows (the residual / every kernel is 32 rows wide)",
    ("ttnn/mtp_rows.py", "ROWS"): "carrier tile rows of the V1 round",
    ("ttnn/mtp_k.py", "ROWS"): "carrier tile rows of the k-draft round",
    ("ttnn/kv_quant_rows_plan.py", "N_LANES"): "W2 NaN-flag pages: one per lane row of the 32-row carrier (kernel ABI)",
    ("ttnn/mtp_k.py", "LANES_PER_PAIR"): "16 lane rows per QSA pair in the 32-row carrier",
    ("ttnn/fused/moe_front/__init__.py", "TOKENS"): "moe_front token rows (B = 32 product choice)",
    ("ttnn/fused/experts_stock/__init__.py", "TOKENS"): "decode batch B = 32 (a product choice, not a config field)",
    ("ttnn/fused/greedy_tail/__init__.py", "PACKED_LANES_ROWS"): "64-byte packed rows (the DRAM grain)",
    (
        "ttnn/fused/greedy_tail/__init__.py",
        "PACKED_LANES",
    ): "values per packed row [value | float(id)]: not a batch size",
    ("ttnn/qsa_stock.py", "SCRATCH_ROWS"): "KV rows reserved per user region for the draft passes: not a batch size",
    (
        "ttnn/qsa_rows.py",
        "SUB_ROWS_MAX",
    ): "cap on the query rows of one score / top-k / sparse_sdpa call of the rows path (persistent per-n constants <= 8 MB): a memory bound, not a batch size",
    (
        "ttnn/fused/moe_block/__init__.py",
        "STREAM_MAX_ROWS",
    ): "K2 stream path limit, live rows <= 8 (D-253: rows 16 / 32 run the stock block): a measured kernel property, not a batch size",
}


def literal_batch_constants(root: Path) -> set[tuple[str, str]]:
    out = set()
    for f in sorted(root.rglob("*.py")):
        rel = f.relative_to(root).as_posix()
        if rel.startswith(("tests/", "demo/")) or "/tests/" in rel:
            continue
        for node in ast.parse(f.read_text()).body:
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
                if isinstance(node, ast.AnnAssign)
                else []
            )
            value = getattr(node, "value", None)
            if not (
                isinstance(value, ast.Constant) and isinstance(value.value, int) and not isinstance(value.value, bool)
            ):
                continue
            out |= {(rel, t.id) for t in targets if isinstance(t, ast.Name) and NAME.search(t.id)}
    return out


def test_no_new_literal_batch_constants():
    found = literal_batch_constants(PKG)
    new = sorted(found - set(KNOWN))
    assert (
        not new
    ), f"new module-level literal batch constants {new}: derive them from BConfig / ModelOptions.live (or add to KNOWN with the reason)"
    assert not sorted(set(KNOWN) - found), "KNOWN lists a constant that no longer exists: remove it"


def test_the_lint_sees_a_new_constant(tmp_path):
    (tmp_path / "x.py").write_text(
        "USERS = 32\nMAX_USERS: int = 8\nTILE = 32\nname = 'USERS'\nROWS = compute()\nFLAG = True\nTOKENS = True\n"
    )
    assert literal_batch_constants(tmp_path) == {("x.py", "USERS"), ("x.py", "MAX_USERS")}
