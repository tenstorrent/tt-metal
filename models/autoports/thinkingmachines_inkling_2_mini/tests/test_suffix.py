# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cached prompt cost with shared KV and observed expert sets."""

import unittest

import torch

from ..tt.roofline import FF, VISITS, H, decode, suffix_bytes


class SuffixTest(unittest.TestCase):
    def test_single_row(self):
        routes = torch.arange(8).expand(len(VISITS), 1, 8)
        self.assertEqual(suffix_bytes(routes, 32768, paired_visits=12), decode(1, 32768, paired_visits=12))

    def test_overlap(self):
        routes = torch.arange(8).expand(len(VISITS), 16, 8).clone()
        routes[0, 1:, :] += 3
        expected = decode(1, 4096, scaled=True)
        expected.update(embed=15 * H * 2, gate_up=3 * H * FF * 4, down=3 * H * FF * 2)
        self.assertEqual(suffix_bytes(routes, 4096, scaled=True), expected)
        routes[1, 0] = 0
        with self.assertRaises(ValueError):
            suffix_bytes(routes, 4096)
