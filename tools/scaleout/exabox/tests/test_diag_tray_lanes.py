#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""galaxy/tray_lanes.py gather_senders: chunk_load.py's h3 link-data readback on the full mesh and on --trays lanes."""

from __future__ import annotations

import sys
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "health_check_test_suite" / "galaxy"))

import tray_lanes as tl  # noqa: E402


def readback(rows, cols, lanes):
    """Every (receiver, sender, axis) the readback compares. The sender's row and column index a rows x cols pattern
    table (as chunk_load's src[sr][sc] does); the pattern must name the sender's chip in the receiver's lane."""
    n = rows * cols
    chips = list(range(lanes * n))  # the joined chip list
    table = [[r * cols + c for c in range(cols)] for r in range(rows)]
    out = []
    for ax in (0, 1):
        for i in chips:
            for si, sr, sc in tl.gather_senders(i, rows, cols, ax):
                assert 0 <= sr < rows and 0 <= sc < cols
                if chips[i - i % n + table[sr][sc]] != chips[si]:
                    raise AssertionError(f"chip {i}: sender {si} is not the chip the pattern ({sr}, {sc}) names")
                out.append((i, si, ax))
    return out


class TestGatherSenders(unittest.TestCase):
    def test_trays_1_2_on_2x4_lanes(self):
        pairs = readback(2, 4, lanes=2)
        self.assertEqual(len(pairs), 16 * 2 + 16 * 4)
        self.assertTrue(all(i // 8 == si // 8 for i, si, _ in pairs))  # senders stay in the receiver's tray
        self.assertEqual(sum(i != si for i, si, _ in pairs), 16 * 1 + 16 * 3)  # links crossed

    def test_a_mapping_that_leaves_its_lane_fails(self):
        right = tl.gather_senders

        def wrong(i, rows, cols, ax):  # joined index without the lane base
            return [(sr * cols + sc, sr, sc) for _, sr, sc in right(i, rows, cols, ax)]

        with mock.patch.object(tl, "gather_senders", wrong):
            with self.assertRaises(AssertionError):
                readback(2, 4, lanes=2)

    def test_full_mesh(self):
        pairs = readback(4, 8, lanes=1)
        self.assertEqual(sum(i != si for i, si, _ in pairs), 32 * 3 + 32 * 7)
        self.assertEqual(tl.gather_senders(9, 4, 8, 0), [(1, 0, 1), (9, 1, 1), (17, 2, 1), (25, 3, 1)])
        self.assertEqual(tl.gather_senders(9, 4, 8, 1), [(8 + c, 1, c) for c in range(8)])


if __name__ == "__main__":
    unittest.main()
