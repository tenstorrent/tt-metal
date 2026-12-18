# SPDX-License-Identifier: Apache-2.0
"""CPU test of APC eligibility at cache dtype and capacity boundaries."""

import unittest

from .cache_size import BF16_SLOTS, PREFIX_LIMIT, SNAPSHOT_BYTES, CacheSize


class TestCacheSize(unittest.TestCase):
    def test_page_reservations(self):
        for users in (1, 4, 8, 16):
            last = BF16_SLOTS - 32 * users
            dense = CacheSize(last, users)
            self.assertFalse(dense.compact)
            self.assertEqual(dense.slots, BF16_SLOTS)
            self.assertEqual(dense.kv_bytes, BF16_SLOTS * 10240)
            compact = CacheSize(last + 1, users)
            self.assertTrue(compact.compact)
            self.assertEqual(compact.slots, BF16_SLOTS + 32)
            self.assertEqual(compact.kv_bytes, (BF16_SLOTS + 32) * 6400)
            with self.assertRaises(ValueError):
                dense.check_prefix(16, 128)
            dense.check_prefix(0, 128)
            compact.check_prefix(16, 128)

    def test_swe_budgets(self):
        self.assertEqual(SNAPSHOT_BYTES, 7102464)
        for users, tokens, compact in ((4, 524288, False), (8, 819200, True)):
            budget = CacheSize(tokens, users)
            self.assertEqual(budget.compact, compact)
            self.assertLessEqual(budget.kv_bytes, PREFIX_LIMIT + users * 32 * budget.bytes_per_token)
            budget.check_prefix(32, 128)
            for slots, chunk in ((33, 128), (1, 16)):
                with self.assertRaises(ValueError):
                    budget.check_prefix(slots, chunk)
        for users, tokens in ((4, 524289), (8, 838849), (8, 1048576)):
            with self.assertRaises(ValueError):
                CacheSize(tokens, users).check_prefix(1, 128)
