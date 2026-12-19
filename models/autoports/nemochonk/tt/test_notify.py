# SPDX-License-Identifier: Apache-2.0
import unittest
from collections import Counter

from .gdp.notify import notifications


class Notify(unittest.TestCase):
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
