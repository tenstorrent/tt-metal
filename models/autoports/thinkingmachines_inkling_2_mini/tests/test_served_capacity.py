# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Bound required hybrid pages with a single chunk budget shared by all requests."""

import unittest

import torch

from ..tt.hybrid_layout import BLOCK, GROUPS, WINDOW, check_pages

POOL = 9232
CHUNK = 2048


class ServedCapacity(unittest.TestCase):
    def test_alignment_bound(self):
        # The oldest visible token may be the last token of its page.
        # Enumerate every possible alignment and chunk size.
        start = torch.arange(WINDOW, WINDOW + BLOCK)[:, None]
        n = torch.arange(1, CHUNK + 1)[None, :]
        count = (start + n - 1) // BLOCK - (start - WINDOW + 1) // BLOCK + 1
        self.assertTrue(torch.equal(count.amax(dim=0), ((n + WINDOW + 2 * BLOCK - 3) // BLOCK).flatten()))

    def test_long_requests(self):
        for users, prompt, lengths, required in (
            (1, 1048448, [CHUNK], 8318),
            (16, 65408, [83] + [131] * 15, 9068),
        ):
            with self.subTest(users=users):
                self.assertEqual(sum(lengths), CHUNK)
                columns = (prompt + 128) // BLOCK
                self.assertEqual(users * columns * BLOCK, 1048576)
                # Sum of floors <= floor of sum. Per-row distinct global
                # pages include projected output even before its first token.
                local = (CHUNK + users * (WINDOW + 2 * BLOCK - 3)) // BLOCK
                self.assertEqual(1 + users * columns + (GROUPS - 1) * local, required)
                self.assertLessEqual(required, POOL)

                # Attain that local bound with a legal, maximally misaligned
                # chunk, preserving page zero. Pre-lease all global pages.
                starts = torch.full((users,), prompt - CHUNK - 2, dtype=torch.int32)
                ends = starts + torch.tensor(lengths, dtype=torch.int32)
                self.assertTrue((ends <= prompt).all())
                table = torch.zeros(users, GROUPS, columns, dtype=torch.int32)
                table[:, -1] = torch.arange(1, users * columns + 1).reshape(users, columns)
                cursor = users * columns + 1
                for i, (lo, hi) in enumerate(zip(starts.tolist(), ends.tolist())):
                    a, b = (lo - WINDOW + 1) // BLOCK, (hi - 1) // BLOCK + 1
                    for g in range(GROUPS - 1):
                        table[i, g, a:b] = torch.arange(cursor, cursor + b - a)
                        cursor += b - a
                self.assertEqual(cursor, required)
                self.assertEqual(table.unique().numel(), required)
                check_pages(table, ends - 1, POOL, starts=starts)
                table[0, 0, (int(starts[0]) - WINDOW + 1) // BLOCK] = 0
                with self.assertRaisesRegex(ValueError, "live hybrid page"):
                    check_pages(table, ends - 1, POOL, starts=starts)
