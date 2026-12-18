# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the optional two-term attention cache."""

import unittest
from types import SimpleNamespace

from ..tt.decoder.variants import float_history, paired_cache, paired_visits
from ..tt.roofline import decode


class TestPairedCache(unittest.TestCase):
    base = ("INKLING_FIXED_SPLITS", "INKLING_FP16_KV")

    def test_groups(self):
        raw = SimpleNamespace(shape=(12 * 9232, 128))
        standard = SimpleNamespace(shape=(4 * 9232, 128, 128))
        paired = SimpleNamespace(shape=(8 * 9232, 128, 128))
        for selection, n in [((), 0), (("INK_PAIR_FIRST",), 6), (("INK_PAIR_TWO",), 12), (("INK_PAIR_ALL",), 48)]:
            flags = self.base + selection
            self.assertEqual(paired_visits(flags), n)
            for i in range(48):
                self.assertEqual(paired_cache(flags, i, raw, paired if i < n else standard), i < n)
                if i < n:
                    with self.assertRaises(ValueError):
                        paired_cache(flags, i, raw, standard)

    def test_bad_flags(self):
        for f in [
            ("INK_PAIR_TWO",),
            self.base + ("INK_PAIR_TWO", "INK_PAIR_FIRST"),
            ("INK_PAIR_ALL",),
            self.base + ("INK_PAIR_FIRST", "INK_PAIR_ALL"),
        ]:
            with self.assertRaises(ValueError):
                paired_visits(f)

    def test_history(self):
        self.assertFalse(float_history(self.base))
        with self.assertRaises(ValueError):
            float_history(("INK_FLOAT_RING",))
        self.assertTrue(float_history(("INK_FLOAT_RING", "INK_PRECISE_HISTORY")))
        for n in (0, 1, 2, 3, 4096):
            self.assertEqual(decode(1, n, float_ring=True).total() - decode(1, n).total(), 48 * min(n, 3) * 1024)

    def test_traffic(self):
        baseline = decode(1, 32768).total()
        for n in (6, 12, 48):
            extra = decode(1, 32768, paired_visits=n).total() - baseline
            self.assertEqual(extra, (n // 6) * (32768 + 5 * 1023) * 1024)
