# SPDX-License-Identifier: Apache-2.0
"""Audit the logical work of the three-update recurrent scan."""

import unittest

from ..floors import prefill
from ..report_speed import DRAM, decode_floor, includes_recurrence, tail_bytes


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

    def test_program_reads(self):
        self.assertEqual(tail_bytes(0), (0, 0))
        self.assertEqual(tail_bytes(4), (2979840, 3293184))
        self.assertEqual(tail_bytes(6), (4469760, 4939776))
        self.assertEqual(tail_bytes(6, stagger=True), (4841856, 4939776))
        with self.assertRaises(ValueError):
            tail_bytes(4, stagger=True)
        raw = {name: 500 for names in DRAM.values() for name in names}
        raw["wide norm"] = 101
        base = decode_floor(raw)
        moved = decode_floor(raw, (20 * 40 * 80 * 2048, 28 * 4469760, 28 * 4939776))
        self.assertAlmostEqual(sum(base.values()), sum(moved.values()))
        sparse = decode_floor(raw, (20 * 40 * 80 * 2048, 28 * 4469760, 28 * 4939776), 8 * 40 * 80 * 2048)
        self.assertAlmostEqual(sparse["*"] - moved["*"], 0.1024)
        self.assertAlmostEqual(moved["E"] - sparse["E"], 0.1024)
        self.assertAlmostEqual(sum(sparse.values()), sum(base.values()))
        self.assertAlmostEqual(moved["M"] - base["M"], 0.01156)
        self.assertAlmostEqual(base["E"] - moved["E"], 0.01156)
        with self.assertRaises(ValueError):
            tail_bytes(7)

    def test_extension(self):
        for start in (32768, 1044480):
            for n in (128, 512, 2048, 4096):
                extra = prefill(start + n)["GDP recurrence"] - prefill(start)["GDP recurrence"]
                self.assertTrue(includes_recurrence({"recurrence_s": extra}, n))
