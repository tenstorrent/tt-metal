# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the diagnostic bank and distance sweeps without opening the mesh."""

import unittest

import torch

from .history_extent import region, study


class TestHistoryExtent(unittest.TestCase):
    def setUp(self):
        self.pages = torch.zeros((6, 256), dtype=torch.int32)
        self.pages[:-1, -8:] = torch.arange(1, 41).view(5, 8)
        self.pages[-1] = torch.arange(41, 297)

    def test_indices(self):
        self.assertEqual(region(self.pages, 128).tolist(), [8, 16, 24, 32, 40, 296])
        for n in (2, 4, 8, 16, 256):
            self.assertEqual(len(region(self.pages, 128 * n)), 5 * min(8, n) + n)
        for n in (0, 127, 32769, 65536):
            with self.assertRaises(ValueError):
                region(self.pages, n)
        for invalid in (0, 32, -1):
            self.pages[-1, -1] = invalid
            with self.assertRaises(ValueError):
                region(self.pages, 128)

    def test_sequence(self):
        saved = torch.zeros((8, 4, 310), dtype=torch.bfloat16)
        sub = saved.clone()
        sub[:, :, 1:297] = 1
        chips = saved.clone()
        snaps = {}

        def run(label):
            snaps[label] = int(chips.float().sum())
            return chips

        study(saved, sub, self.pages, lambda i, x: chips[i].copy_(x), run, saved, sub)
        self.assertEqual(snaps["visits=[0,12)"], 2 * 4 * 296)
        self.assertEqual(snaps["visits=[42,48)"], 4 * 296)
        self.assertEqual(snaps["last=256"], 8 * 4 * 6 * 2)
        self.assertEqual(snaps["last=4096"], 8 * 4 * (40 + 32))
        self.assertEqual(snaps["reset_end"], 0)
