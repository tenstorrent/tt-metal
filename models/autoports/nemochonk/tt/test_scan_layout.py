# SPDX-License-Identifier: Apache-2.0
"""Check multicast envelopes on all eleven-column worker maps."""

import itertools
import unittest

from .scan_layout import strips


class ScanLayout(unittest.TestCase):
    def test_multicast(self):
        for xs in itertools.combinations(range(1, 15), 11):
            groups, loaders = strips(xs)
            self.assertEqual([len(g) for g in groups], [16] * 6)
            self.assertEqual(len(loaders), 12)
            assignments = [xy for group in groups for xy in group] + loaders + [(9, 9), (10, 9)]
            self.assertCountEqual(assignments, itertools.product(range(11), range(10)))
            occupied = set()
            for shard, group in enumerate(groups[:5]):
                x0, y0 = loaders[shard]
                direction = 1 if shard % 2 == 0 else -1
                for x, y in group:
                    self.assertGreater(direction * (y - y0), 0)
                    self.assertGreaterEqual(direction * (xs[x] - xs[x0]), 0)
                columns = {xs[x] for x, y in group}
                self.assertEqual(len(columns), 2)
                footprint = set(range(min(columns), max(columns) + 1))
                self.assertTrue(occupied.isdisjoint(footprint))
                occupied.update(footprint)
                self.assertIn(xs[x0], columns)
                self.assertEqual({y for x, y in group}, {y0 + direction * i for i in range(1, 9)})
