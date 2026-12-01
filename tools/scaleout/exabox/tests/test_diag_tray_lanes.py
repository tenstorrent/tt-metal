#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""galaxy/tray_lanes.py gather_senders: chunk_load.py's h3 link-data readback on the full mesh and on --trays lanes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "health_check_test_suite" / "galaxy"))

import tray_lanes as tl  # noqa: E402


def readback(rows, cols, lanes):
    """Every (receiver, sender, axis) the readback compares; the sender's row and column index a rows x cols pattern table."""
    out = []
    for ax in (0, 1):
        for i in range(lanes * rows * cols):
            for si, sr, sc in tl.gather_senders(i, rows, cols, ax):
                if not (0 <= sr < rows and 0 <= sc < cols):
                    raise IndexError(f"chip {i}: sender ({sr}, {sc}) outside the {rows}x{cols} pattern table")
                out.append((i, si, ax))
    return out


class TestGatherSenders(unittest.TestCase):
    def test_trays_1_2_on_2x4_lanes(self):
        pairs = readback(2, 4, lanes=2)
        self.assertEqual(len(pairs), 16 * 2 + 16 * 4)
        self.assertTrue(all(i // 8 == si // 8 for i, si, _ in pairs))  # senders stay in the receiver's tray
        self.assertEqual(sum(i != si for i, si, _ in pairs), 16 * 1 + 16 * 3)  # links crossed

    def test_full_mesh(self):
        pairs = readback(4, 8, lanes=1)
        self.assertEqual(sum(i != si for i, si, _ in pairs), 32 * 3 + 32 * 7)
        self.assertEqual(tl.gather_senders(9, 4, 8, 0), [(1, 0, 1), (9, 1, 1), (17, 2, 1), (25, 3, 1)])
        self.assertEqual(tl.gather_senders(9, 4, 8, 1), [(8 + c, 1, c) for c in range(8)])


if __name__ == "__main__":
    unittest.main()
