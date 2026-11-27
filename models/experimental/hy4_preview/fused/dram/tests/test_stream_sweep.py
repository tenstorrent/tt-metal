# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A chip's DRAM read rate with nothing behind the readers (fused/dram/stream.py), against the number of readers a
bank, their placement and their NoC. Data movement only. One HY4_DRAM line a case: GB/s of the chip (median, min,
max of LAUNCHES launches), the slowest and the fastest bank, the link model's figures for the same readers.

    rect    fused/moe place_rect as it is: the n nearest of a bank's 10 cores (its half row, then its second)
    route   place_rect's "route" rule (HY4_MOE_PLACE=route): the same for n <= 5, then the bank's row on the
            other side where it has one
    row     every reader on the bank's endpoint row, from the anchor east (links.row_cores)
    n0+n1   n0 readers a bank on NoC 0 (row) and n1 on NoC 1 (links.two_noc)
HY4_DRAM_STREAM_CASES selects by name (comma separated; default: all). Mock: every case's program is compiled and
checked. test_mesh runs two cases on all 32 chips at once (every chip on its own; the placement is chip (0, 0)'s)."""

import json
import os
import statistics
from pathlib import Path

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dram import links as K
from models.experimental.hy4_preview.fused.dram.stream import MOCK, StreamOnly
from models.experimental.hy4_preview.fused.moe.program import bank_anchors
from models.experimental.hy4_preview.tt import prefill_bridge as pb

LAUNCHES = 5
BANK_BYTES = 8 << 20
galaxy = pytest.mark.parametrize("device_params, mesh_device", [(pb.device_params(), (8, 4))], indirect=True, ids=["8x4"])


def chip_like(device):
    """A links.Chip whose NoC 0 anchors are the device's (the harvesting of the columns that matter)."""
    anchors = [(a.x, a.y) for a in bank_anchors(device)]
    board = json.loads((Path(__file__).parent.parent / "board_chips.json").read_text())["0, 0"]["harvest_mask"]
    for mask in (board, 1 << 12, 1 << 6, 0b11 << 12, (1 << 13) | (1 << 6), (1 << 6) | (1 << 5), 0):
        chip = K.Chip(mask)
        if chip.anchors(0) == anchors:
            return chip
    raise AssertionError(f"no chip model for the anchors {anchors}")


def cases(ref):
    out = {}
    for n in (1, 2, 3, 4, 6, 10):
        out[f"rect_n{n}"] = (K.experts(ref, n=n), {})
    for n in (6, 10):
        out[f"route_n{n}"] = (K.experts(ref, route=True, n=n), {})
        out[f"row_n{n}"] = (K.experts_row(ref, n, None), {})
    # the experts' own split of a bank: 6 gate|up cores with 2 / 3 of the bytes, 4 down cores with 1 / 3
    out["rect_6g4d"] = (K.experts(ref), {})
    out["route_6g4d"] = (K.experts(ref, route=True), {})
    out["row_6g4d"] = (K.experts_row(ref, 10, 6), {})
    for n0, n1 in ((0, 1), (0, 2), (0, 4), (1, 1), (2, 2), (3, 3), (5, 5), (6, 4)):
        out[f"noc_{n0}+{n1}"] = (K.two_noc(ref, n0, n1), {})
    # one and two readers a bank with more blocks in flight: what one reader can pull
    for n in (1, 2):
        out[f"rect_n{n}_flight4"] = (K.experts(ref, n=n), dict(ring=6, extra=3))
        out[f"rect_n{n}_flight10"] = (K.experts(ref, n=n), dict(ring=12, extra=9))
    return out


def measure(device, op, readers, tag, chip):
    plan = op.plan(readers, BANK_BYTES)
    model = K.describe(chip, readers)
    if MOCK:
        op.run(plan)
        logger.info(f"HY4_DRAM stream {tag}: compiled; model worst link {model['worst_load']} banks {model['worst_banks']}")
        return None
    runs = []
    for _ in range(LAUNCHES):
        stamps = op.run(plan)[0]
        runs.append(op.rates(plan, stamps))
    med = lambda key: statistics.median(r[key] for r in runs)
    logger.info(
        f"HY4_DRAM stream {tag}: {len(plan) // K.BANKS} readers a bank, {runs[0]['mb']:.1f} MB: "
        f"{med('gbs'):.1f} GB/s (min {min(r['gbs'] for r in runs):.1f}, max {max(r['gbs'] for r in runs):.1f}; by the "
        f"readers' own clocks {med('gbs_own'):.1f}), {med('us'):.1f} us; banks {med('bank_min'):.1f} .. "
        f"{med('bank_max'):.1f} GB/s; a reader {med('reader_gbs_min'):.2f} .. {med('reader_gbs_max'):.2f} GB/s; first "
        f"reads within {med('start_spread_us'):.1f} us; model: worst link {model['worst_load']} bank units, banks "
        f"{model['worst_banks']}, off-row {model['off_row']}, cap {model['cap']}"
    )
    last = runs[-1]
    logger.info(f"HY4_DRAM stream {tag} per bank GB/s (last launch): " + ", ".join(f"{b}: {v:.1f}" for b, v in sorted(last["bank_gbs"].items())))
    return med("gbs")


def test_sweep(device):
    chip = chip_like(device)
    table = cases(chip)
    names = [n for n in os.environ.get("HY4_DRAM_STREAM_CASES", ",".join(table)).split(",") if n]
    logger.info(f"HY4_DRAM stream anchors {chip.anchors(0)} (model chip mask {chip.harvest_mask:#x}); cases {names}")
    ops = {}
    for name in names:
        readers, kw = table[name]
        key = tuple(sorted(kw.items()))
        if key not in ops:
            ops[key] = StreamOnly(device, **kw)
        measure(device, ops[key], readers, name, chip)


@galaxy
def test_mesh(mesh_device):
    """Every chip of the mesh at once, each on its own: the two expert placements, the 6 + 4 split, by chip."""
    chip = chip_like(mesh_device)
    table = cases(chip)
    op = StreamOnly(mesh_device)
    rows, cols = tuple(mesh_device.shape)
    for name in [n for n in os.environ.get("HY4_DRAM_MESH_CASES", "rect_6g4d,route_6g4d").split(",") if n]:
        readers, _ = table[name]
        plan = op.plan(readers, BANK_BYTES)
        if MOCK:
            op.run(plan)
            continue
        per_chip = []
        for _ in range(LAUNCHES):
            per_chip.append([op.rates(plan, stamps)["gbs"] for stamps in op.run(plan)])
        med = [statistics.median(r[i] for r in per_chip) for i in range(rows * cols)]
        kinds = {}
        for i, v in enumerate(med):
            a = mesh_device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, ttnn.MeshCoordinate(i // cols, i % cols))
            a = [a[b] for b in sorted(a)] if isinstance(a, dict) else list(a)
            kinds.setdefault(max(c.x for c in a), []).append(v)
        logger.info(f"HY4_DRAM mesh {name}: GB/s by chip (row-major) {[round(v, 1) for v in med]}")
        for col, vs in sorted(kinds.items()):
            logger.info(f"HY4_DRAM mesh {name}: the {len(vs)} chips whose right banks' column is {col}: median {statistics.median(vs):.1f}, min {min(vs):.1f}, max {max(vs):.1f} GB/s")
