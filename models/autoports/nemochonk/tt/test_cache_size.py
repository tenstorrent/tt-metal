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

    def test_conversation(self):
        from .cache_size import ConversationPool

        arena = ConversationPool(884736, 16, 131072)
        self.assertFalse(arena.compact)
        self.assertEqual(arena.slots, 885248)
        self.assertEqual(arena.kv_bytes, 885248 * 8 * 2 * (512 + 128))
        ordinary = CacheSize(arena.requested, arena.users)
        self.assertTrue(ordinary.compact)
        with self.assertRaises(ValueError):
            ordinary.check_prefix(32, 4096)
        for shape in [(884736, 8, 131072), (884704, 16, 131072), (884736, 16, 65536)]:
            with self.assertRaises(ValueError):
                ConversationPool(*shape)
        for n, t in [(31, 4096), (32, 2048), (33, 4096), (0, 4096)]:
            with self.assertRaises(ValueError):
                arena.check_prefix(n, t)
        arena.check_prefix(32, 4096)
        least = (arena.kv_bytes + 32 * SNAPSHOT_BYTES + (1 << 30)) // 8
        contiguous = arena.slots * 1024 // 8
        arena.check_memory(arena.slots, least, contiguous)
        for slots, free, largest in [
            (arena.slots - 32, least, contiguous),
            (arena.slots, least - 1, contiguous),
            (arena.slots, least, contiguous - 1),
        ]:
            with self.assertRaises(ValueError):
                arena.check_memory(slots, free, largest)
