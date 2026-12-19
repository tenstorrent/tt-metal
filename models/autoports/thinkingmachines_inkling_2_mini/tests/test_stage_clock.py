# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Integrity and attribution checks for the second prefill trace."""

import unittest

import torch

from .chunk_trace import bank_times, intervals


class MarkerTests(unittest.TestCase):
    def clocks(self, *values):
        rows = []
        for i, value in enumerate(values):
            hi, lo = divmod(value, 2**32)
            rows.append([lo, i, lo ^ i ^ 0x974D83AB, hi, hi ^ lo ^ i ^ 0x4FA719CB, 0, 0, 0])
        return torch.tensor(rows).int().repeat(4, 1, 1)

    def test_rollover(self):
        clock = self.clocks(2**32 - 65, 2**32 + 70)
        data = []
        parts, spread = intervals(clock, ["begin", "marker"], detail=data)
        self.assertEqual(data, [0.0001])
        self.assertEqual(parts["marker"], data[0])
        self.assertEqual(spread, 0)
        for field in range(5):
            bad = clock.clone()
            bad[2, 1, field] ^= 1
            with self.assertRaises(ValueError):
                intervals(bad, ["begin", "marker"])

    def test_ambiguous(self):
        for gap in (0, 4_100_000_000, 2**32 + 135):
            with self.assertRaises(ValueError):
                intervals(self.clocks(1, 1 + gap), ["begin", "marker"])

    def test_banks(self):
        labels = ["begin", "other"] + ["attention", "experts"] * 48 + ["other"]
        visits = [-1, -1] + [i // 2 for i in range(96)] + [-1]
        times = [0.1] + [1.0, 2.0] * 48 + [0.2]
        groups = bank_times(labels, visits, times)
        self.assertEqual(groups, [{"sliding": 5, "global": 1, "experts": 12}] * 8)
        with self.assertRaises(ValueError):
            bank_times(labels[:-2], visits[:-2], times[:-2])
        visits[-2] = 45
        with self.assertRaises(ValueError):
            bank_times(labels, visits, times)
