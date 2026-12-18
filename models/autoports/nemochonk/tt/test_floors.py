# SPDX-License-Identifier: Apache-2.0
"""Audit the logical work of the three-update recurrent scan."""

import unittest

from ..floors import prefill
from ..report_speed import includes_recurrence


class Floors(unittest.TestCase):
    def test_useful_scan(self):
        # A full FPU tile has 32 cubed MACs. Per chip 32 layers, six
        # heads, seven products, each equivalent to a quarter tile.
        for length in (128, 4096, 32768, 1048576):
            for shards in (1, 4):
                work = prefill(length, index_shards=shards)
                old = prefill(length, index_shards=shards, recurrence=False)
                added = work.pop("GDP recurrence")
                self.assertEqual(work, old)
                self.assertAlmostEqual(added, length * 336 * 64 / (110 * 1350e6), places=13)
                self.assertTrue(includes_recurrence({"recurrence_s": added}, length))
                self.assertFalse(includes_recurrence({}, length))
                with self.assertRaises((ValueError, AssertionError)):
                    includes_recurrence({"recurrence_s": added * 0.99}, length)

    def test_extension(self):
        for start in (32768, 1044480):
            for n in (128, 512, 2048, 4096):
                extra = prefill(start + n)["GDP recurrence"] - prefill(start)["GDP recurrence"]
                self.assertTrue(includes_recurrence({"recurrence_s": extra}, n))
