# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check bank boundaries, padded tails and independent last-token indices."""

import unittest

import torch

from ..tt.wide.segments import capacity, concatenate, controls


class TestSegments(unittest.TestCase):
    def test_extents(self):
        lengths = [1, 2, 7, 124, 125, 126, 127, 128, 129, 257, 382]
        self.assertEqual(sum(map(capacity, lengths)), 2048)
        tokens = torch.arange(len(lengths) * 400).reshape(len(lengths), -1)
        table = torch.arange(1, len(lengths) * 6 * 4 + 1).reshape(len(lengths), 6, 4)
        ids, pages, last = concatenate(tokens, lengths, table)
        mask = controls(lengths, len(ids), pages).tolist()
        for j in range(len(ids)):
            p = j // 128
            base = ((mask[-1] & ((2 << p) - 1)).bit_length() - 1) * 128
            user = (mask[-1] & ((2 << p) - 1)).bit_count() - 1
            end = (p + 1) * 128 - ((mask[p // 4] >> (8 * (p % 4))) & 255)
            self.assertEqual(end, min((p + 1) * 128, last[user] + 1))
            self.assertTrue(torch.equal(pages[:, p], table[user, :, (j - base) // 128]))
            self.assertEqual(int(ids[j]), int(tokens[user, j - base]) if j < end else 0)
        self.assertTrue(torch.equal(ids[last], tokens[torch.arange(len(tokens)), torch.tensor(lengths) - 1]))

    def test_single_page(self):
        for n in range(1, 129):
            for count in (2, 4, 8, 16):
                pages = torch.arange(1, count + 1)
                mask = controls([n] * count, count * 128, pages)
                self.assertEqual(int(mask[4]), (1 << count) - 1)
                self.assertEqual(int(mask[0]) % 256, 128 - n)

    def test_invalid(self):
        for lengths, width, pages in (
            ([128], 128, [1]),
            ([129, 128], 256, [1, 2]),
            ([1, 1], 256, [3, 3]),
            ([1, 2], 256, [0, 1]),
            ([2048, 1], 2176, list(range(1, 18))),
        ):
            with self.assertRaises(ValueError):
                controls(lengths, width, torch.tensor(pages))
