# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The link model's table for this board: python table.py [board_chips.json]. Per stream and placement, over the 32
chips (their harvesting masks from tests/test_chip_probe.py's board run): cores a bank, the most loaded link in
bank units (min .. max over the chips), how many chips have a link over one link's capacity, the cap."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import links as K  # noqa: E402


def streams(ref):
    core_share = 10.6 / K.BANK_GBS  # a router core's measured read rate (PASS_TIME 2.3), in bank units
    return {
        "experts, today (rect, 6 gate|up + 4 down)": K.experts(ref),
        "experts, route (HY4_MOE_PLACE=route)": K.experts(ref, route=True),
        "experts, every bank on its row (nothing reserved)": K.experts(ref, route=True, reserved={}),
        "experts on the root, today (4 + 4)": K.experts(ref, gate_up_cols=2),
        "experts on the root, route": K.experts(ref, route=True, gate_up_cols=2),
        "HEAD, 8 units a bank": K.head_units(ref),
        "scan keys, grid (user, bank), all users streaming": K.scan_grid(8),
        "router, column 6, a core at 10.6 GB/s": [(b, n, c, core_share) for b, n, c, _ in K.router_column(ref)],
        "router on the root, column 11": [(b, n, c, core_share) for b, n, c, _ in K.router_column(ref, 11)],
        "ttnn DRAM-sharded matmul, 2 readers, before PR 67360": K.pr_matmul(ref, 2, False),
        "ttnn DRAM-sharded matmul, 2 readers, after": K.pr_matmul(ref, 2, True),
    }


def main(path):
    board = json.load(open(path))  # tests/test_chip_probe.py on the board (log g50d2_probe_board), a record a chip
    ref = K.Chip(board["0, 0"]["harvest_mask"])
    chips = {c: K.Chip(rec["harvest_mask"]) for c, rec in board.items()}
    print(f"reference chip (0, 0): mask {ref.harvest_mask:#x}, columns {ref.col_x}, anchors {ref.anchors(0)}")
    print("| stream, placement | cores a bank | worst link, bank units (min .. max over chips) | banks on it | chips with a link over 1.35 | off-row readers | cap | chip GB/s at the cap (whole stream) |")
    print("|---|---|---|---|---|---|---|---|")
    for name, readers in streams(ref).items():
        ds = {c: K.describe(chip, readers) for c, chip in chips.items()}
        w = [d["worst_load"] for d in ds.values()]
        over = sum(1 for d in ds.values() if d["links_over"])
        worst_chip = max(ds, key=lambda c: ds[c]["worst_load"])
        d = ds[worst_chip]
        whole = [d2["whole_gbs"] for d2 in ds.values()]
        print(f"| {name} | {d['cores_per_bank'][0]} | {min(w):.2f} .. {max(w):.2f} | {d['worst_banks']} | {over} | {d['off_row']} | "
              f"{min(d2['cap'] for d2 in ds.values()):.2f} | {min(whole):.0f} .. {max(whole):.0f} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "board_chips.json"))
