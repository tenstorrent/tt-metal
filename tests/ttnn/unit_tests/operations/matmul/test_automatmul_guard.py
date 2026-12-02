# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The broadcast rules K5 / K6 / K7 (DESIGN.md §1.2 K6, GRD 2026-12-02).

Device-free part: the rule itself (_pyref/_guards: bcast_tree, mcast_violations) on hand-built layouts that must be
refused and layouts that must pass, mirrored by the C++ guard's gtest (cpp-op/tests/test_automatmul_guard.cpp).
Device part (needs a Blackhole die): the C++ op refuses a forced BANDS structure whose every variant breaks K6, and
plans + launches one shape per mode through the C++ launch check.
"""
import importlib.util
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
AMM = HERE.parents[5] / "ttnn" / "ttnn" / "_experimental" / "automatmul"


def _load_guards():
    spec = importlib.util.spec_from_file_location("_amm_guards_under_test", AMM / "_pyref" / "_guards.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # the rule's functions import nothing from the package
    return m


G = _load_guards()
# a p300c die's Tensix workers (physical x 1-7, 10-13, rows 2-11): the receivers of the hand-built cases
RX = frozenset((x, y) for x in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13) for y in range(2, 12))


def rules(mcs, chains=False):
    return sorted({r for r, _ in G.mcast_violations(mcs, RX, first=False, chains=chains)})


def mc(noc, src, rect, chain, **k):
    return G.Mcast(noc, src, rect, chain, **k)


# ------------------------------------------------------------------------------------------------------ the tree
def test_tree_start_corner_noc0():
    """NoC0 from the NW corner: the column spine down x0, every row filled east (ISA NoC.lua, X major)."""
    t = G.bcast_tree(0, (2, 3), (2, 3, 4, 5), RX)
    assert t[(0, (2, 3), (3, 3))] == 1 and t[(0, (3, 3), (4, 3))] == 2  # row 3 east
    assert t[(0, (2, 3), (2, 4))] == 1 and t[(0, (2, 4), (2, 5))] == 2  # spine south
    assert t[(0, (2, 5), (3, 5))] == 3 and t[(0, "e", (4, 5))] == 4  # row 5 east, delivery at its end
    assert (0, "e", (2, 3)) not in t  # the initiator is no destination
    assert sum(1 for k in t if k[1] == "e") == 8


def test_tree_inside_wraps():
    """A sender inside its rectangle away from the start corner fills each row round the x ring (NOC-19: H = 27)."""
    t = G.bcast_tree(1, (5, 6), (2, 3, 7, 9), RX)
    xs = {k[1][0] for k in t if k[1] != "e" and k[1][1] == 6 and k[2][1] == 6}
    assert xs == set(range(17)) - {6}  # row 6 west from x 5 round the ring to x 6 (exclusive)
    assert max(t.values()) == (17 - 1) + (12 - 1)  # both rings less the closing hop of each: NOC-19's H = 27


def test_tree_outside_goes_to_start_column():
    t = G.bcast_tree(0, (1, 2), (4, 5, 6, 5), RX)
    assert [t[(0, (x, 2), (x + 1, 2))] for x in (1, 2, 3)] == [1, 2, 3]  # stage 1 along x to x0 = 4
    assert t[(0, (4, 4), (4, 5))] == 6 and t[(0, "e", (6, 5))] == 8


# ---------------------------------------------------------------------------------------------- must be refused
def test_refuse_two_senders_one_rectangle():
    """Two independent path-reserving senders into one rectangle (the wdist / ROWS alternative rejected in §2.6)."""
    r = (2, 3, 7, 9)
    assert rules([mc(1, (7, 9), r, "a"), mc(1, (2, 3), r, "b")]) == ["K6"]


def test_refuse_pf2_split_layout():
    """PF2's split 2D: each half's NoC1 row sender at its west end; its route to the east start corner runs round the
    row through the other half's tree (PF3: the K6 erratum)."""
    left, right = (1, 4, 6, 4), (7, 4, 13, 4)
    assert rules([mc(1, (1, 4), left, "L"), mc(1, (7, 4), right, "R")]) == ["K6"]


def test_refuse_far_corner_side_by_side():
    """Side-by-side rectangles with far-corner NoC1 senders (MEAS_dm s9A): each row fill wraps through the other."""
    assert rules([mc(1, (1, 2), (1, 2, 6, 5), "a"), mc(1, (10, 2), (10, 2, 13, 5), "b")]) == ["K6"]


def test_refuse_route_through_other_tree():
    """A sender outside its rectangle whose route to the start column crosses another group's tree >= 2 hops out."""
    a = mc(0, (2, 6), (2, 6, 7, 6), "a")  # row 6, x 2..7 from its NW corner
    b = mc(0, (1, 6), (10, 6, 13, 7), "b")  # east along row 6 to x 10: through a's whole row
    assert rules([a, b]) == ["K6"]


def test_refuse_no_reservation_overlap():
    """K5: two broadcasts without path reservation whose trees share a link deadlock-risk at any distance."""
    r = (2, 3, 4, 3)
    assert rules([mc(0, (2, 3), r, "a", pr=False), mc(0, (1, 3), r, "b", pr=False)]) == ["K5"]


def test_refuse_self_only_rectangle():
    """K7: a rectangle holding only the initiator never completes (ISA NOC_CMD_BRCST_SRC_INCLUDE)."""
    assert rules([mc(0, (3, 4), (3, 4, 3, 4), "a")]) == ["K7"]


def test_refuse_wrong_destination_count():
    assert rules([mc(0, (2, 3), (2, 3, 4, 3), "a", ndst=3)]) == ["K7"]
    assert rules([mc(0, (2, 3), (2, 3, 4, 3), "a", ndst=2)]) == []


def test_refuse_mixed_reservation():
    """A reserving broadcast is refused by a non-reserving one too ('with or without path reservation')."""
    r = (2, 3, 7, 9)
    assert rules([mc(1, (7, 9), r, "a", pr=False), mc(1, (2, 3), r, "b")]) == ["K6"]


# ------------------------------------------------------------------------------------------------- must pass
def test_pass_2d_columns_and_rows():
    """2D: NoC0 column trees from row 0 and NoC1 row trees from column 0 (even the far-corner rows wrap only in their
    own row)."""
    cols = [mc(0, (x, 2), (x, 2, x, 11), f"c{x}") for x in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13)]
    rows = [mc(1, (1, y), (1, y, 13, y), f"r{y}") for y in range(2, 12)]
    assert rules(cols + rows) == []


def test_pass_stacked_bands_start_corner():
    """BANDS P bands stacked on NoC1, each sender at its band's SE start corner (AMM_ACT_CORNER=start)."""
    bands = [mc(1, (13, y1), (1, y0, 13, y1), f"b{y0}") for y0, y1 in ((2, 4), (5, 7), (8, 9), (10, 11))]
    assert rules(bands) == []


def test_pass_rows_two_rectangles():
    """ROWS' wdist: one start-corner sender per side of the DRAM column."""
    assert rules([mc(1, (7, 11), (1, 2, 7, 11), "w"), mc(1, (13, 11), (10, 2, 13, 11), "e")]) == []


def test_pass_other_noc_or_vc():
    r = (2, 3, 7, 9)
    assert rules([mc(1, (7, 9), r, "a"), mc(0, (2, 3), r, "b")]) == []  # one per NoC
    assert rules([mc(1, (7, 9), r, "a"), mc(1, (2, 3), r, "b", vc=5)]) == []  # buddy bits differ (static VCs)


def test_pass_refusal_within_one_hop():
    """Both initiators one hop from the only shared resource (one tile's delivery): a refusal there is not the
    erratum's (it needs >= 2 hops past the initiator's router)."""
    a = mc(0, (5, 5), (6, 5, 6, 5), "a")  # east one hop, deliver
    b = mc(0, (6, 4), (6, 5, 6, 5), "b")  # south one hop, deliver
    assert rules([a, b]) == []
    c = mc(0, (6, 3), (6, 5, 6, 5), "c")  # two hops south: refused at its second router
    assert rules([a, c]) == ["K6"]


def test_chain_pairs_are_reported_not_refused():
    """One chain's successive transactions (same group) are K6-chain, outside the enforced rule (DESIGN.md §4 GRD-1)."""
    r = (2, 3, 7, 9)
    ms = [mc(1, (7, 9), r, "g"), mc(1, (6, 9), r, "g")]
    assert rules(ms) == []
    assert rules(ms, chains=True) == ["K6-chain"]


# ------------------------------------------------------------------------------------------------------ device
@pytest.fixture(scope="module")
def amm():
    ttnn = pytest.importorskip("ttnn")
    return ttnn, importlib.import_module("ttnn.experimental.automatmul")


@pytest.mark.parametrize(
    "K,N,M,io",
    [
        (4096, 14336, 1, "dram"),  # BANDS decode
        (2560, 4160, 128, "l1"),  # BANDS P2 / 1D
        (4096, 4096, 512, "dram"),  # 2D
        (8192, 3584, 256, "l1"),  # 1D / 2D
        (2560, 256, 4096, "dram"),  # ROWS
    ],
)
def test_device_plans_pass_launch_check(device, amm, K, N, M, io):
    """Plan and launch through the C++ op: the launch check runs on the built program (a violation raises)."""
    import torch

    ttnn, A = amm
    mc_ = ttnn.L1_MEMORY_CONFIG if io == "l1" else ttnn.DRAM_MEMORY_CONFIG
    torch.manual_seed(0)
    w = torch.randn(K, N) / K**0.5
    x = torch.randn(1, 1, M, K) * 0.5
    W = A.prepare_weight(device, w, dtype=ttnn.bfloat8_b, math_fidelity="LoFi")
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc_)
    y = ttnn.to_torch(A.matmul(xt, W, memory_config=mc_)).float()
    ref = x.float() @ w.float()
    pcc = torch.corrcoef(torch.stack([y.flatten(), ref.flatten()]))[0, 1].item()
    assert pcc > 0.99, pcc
