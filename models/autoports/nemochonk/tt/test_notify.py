# SPDX-License-Identifier: Apache-2.0
import unittest
from collections import Counter

from .gdp.notify import notifications, query_key_signals
from .next_input import SPARE_COLUMNS, first_column


class Notify(unittest.TestCase):
    def test_rotated_query_key(self):
        heads = list(range(10, 16))
        rotations = [first_column(i) for i in range(32)]
        signals, counts = query_key_signals(heads, SPARE_COLUMNS, rotations)
        arrivals = Counter()
        seen = set()
        for stripe, (row, first) in enumerate(zip(signals, rotations, strict=True)):
            expected = {}
            for i in range(4 if stripe * 5 + 4 in SPARE_COLUMNS else 5):
                tile = stripe * 5 + (first + i) % 5
                col = tile if tile < 147 else SPARE_COLUMNS[tile - 147]
                for x in range(32 * col, 32 * col + 32):
                    head, offset = divmod(x, 784)
                    if offset < 512:
                        self.assertNotIn(x, seen)
                        seen.add(x)
                        expected[head] = i
            self.assertEqual({heads[h]: i for h, i in expected.items()}, {xy: i for i, xy in enumerate(row) if xy})
            self.assertEqual(len(expected), sum(bool(xy) for xy in row))
            arrivals.update(expected.keys())
        self.assertEqual(len(seen), 6 * 512)
        self.assertEqual([arrivals[h] for h in range(6)], [(counts >> (4 * h)) & 15 for h in range(6)])

    def test_coverage(self):
        heads = list(range(10, 16))
        gates = dict(divmod((784 * h + 704) // 32, 5) for h in range(6))
        for split in [False, True]:
            seen = Counter()
            for stripe in range(32):
                rotation = gates.get(stripe, 0)
                early, count, *tail = notifications(stripe, rotation, heads, split)
                if early:
                    self.assertIn(stripe, gates)
                written = set()
                expected = set(range(160 * stripe, 160 * (stripe + 1)))
                for i in range(5):
                    start = 160 * stripe + ((rotation + i) % 5) * 32
                    written.update(range(start, start + 32))
                    for xy in [early] if i + 1 == count else tail if i == 4 else []:
                        if xy:
                            h = heads.index(xy)
                            required = expected.intersection(range(784 * h, 784 * (h + 1)))
                            self.assertTrue(required and required <= written)
                            seen[xy] += 1
            self.assertEqual(seen, {xy: (h * 784 + 783) // 160 - (h * 784) // 160 + 1 for h, xy in enumerate(heads)})
