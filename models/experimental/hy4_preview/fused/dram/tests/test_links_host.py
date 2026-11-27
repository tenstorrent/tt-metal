# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only: the link model (fused/dram/links.py) against what the board's chips report and against the case of
tenstorrent/tt-metal PR 67360, and the row rule of fused/moe place_rect (place_rows.py) with and without "route"."""

import json
from pathlib import Path

from models.experimental.hy4_preview.fused.dram import links as K
from models.experimental.hy4_preview.fused.moe.place_rows import bank_rows

BOARD = json.loads((Path(__file__).parent.parent / "board_chips.json").read_text())
ANCHORS = {
    7: [(0, 9), (0, 0), (0, 7), (0, 3), (7, 9), (7, 1), (7, 6), (7, 4)],
    6: [(0, 9), (0, 0), (0, 7), (0, 3), (6, 9), (6, 1), (6, 6), (6, 4)],
}


def test_model_is_the_board():
    """Every chip: the model's columns and NoC 0 / NoC 1 anchors from the harvesting mask are the probe's."""
    assert len(BOARD) == 32
    kinds = {}
    for coord, rec in BOARD.items():
        chip = K.Chip(rec["harvest_mask"])
        assert chip.col_hops() == rec["col_hops"], coord
        assert [list(a) for a in chip.anchors(0)] == rec["noc0"], coord
        assert [list(a) for a in chip.anchors(1)] == rec["noc1"], coord
        kinds[chip.left] = kinds.get(chip.left, 0) + 1
    assert kinds == {7: 15, 6: 17}


def test_pr_case():
    """The DRAM-sharded matmul's extra readers before the PR: four banks on a column link, two bank units (about
    95 B a cycle on a 64 B link); after: no link above one bank."""
    for rec in BOARD.values():
        chip = K.Chip(rec["harvest_mask"])
        before, after = K.describe(chip, K.pr_matmul(chip, 2, False)), K.describe(chip, K.pr_matmul(chip, 2, True))
        assert before["worst_load"] == 2.0 and len(before["worst_banks"]) == 4 and before["cap"] < 0.7
        assert after["worst_load"] == 1.0 and after["links_over"] == 0


def test_rect_rows_as_they_were():
    for first, anchors in ANCHORS.items():
        half, idle = bank_rows(anchors, 12, 10)
        rows = {b: [y for _, y in h] for b, h in half.items()}
        assert rows == {0: [9, 2], 1: [0, 1], 2: [7, 8], 3: [3, 4], 4: [9, 0], 5: [1, 2], 6: [6, 7], 7: [4, 5]}
        assert all(x0 == anchors[b][0] for b, h in half.items() for x0, _ in h)
        assert idle == {0: [5, 6], first: [3, 8]}


def test_route_rows():
    for first, anchors in ANCHORS.items():
        half, idle = bank_rows(anchors, 12, 10, route=True)
        cells = [c for h in half.values() for c in h]
        assert len(cells) == len(set(cells)) == 16
        assert all(h[0] == anchors[b] for b, h in half.items())  # the first half row: the endpoint's own
        wide = sorted(b for b, h in half.items() if h[0][1] == h[1][1])
        assert wide == [1, 2, 3, 5, 7]  # banks 0 and 4 share row 9; bank 6's row is reserved on the first side
        assert set(idle[0]) >= {5, 6}  # the first side's idle rows stay idle (the layer program's reduce cores)


def test_expert_links():
    """No link of the expert readers carries more than one bank on any chip, with either rule; "route" leaves 15
    readers behind a turn instead of 40. The scan's grid placement has a link above one link's capacity."""
    ref = K.Chip(BOARD["0, 0"]["harvest_mask"])
    for rec in BOARD.values():
        chip = K.Chip(rec["harvest_mask"])
        rect, route = K.describe(chip, K.experts(ref)), K.describe(chip, K.experts(ref, route=True))
        assert rect["worst_load"] <= 1.0 + 1e-9 and route["worst_load"] <= 1.0 + 1e-9
        assert (rect["off_row"], route["off_row"]) == (40, 15)
        assert K.describe(chip, K.scan_grid(8))["links_over"] > 0
