# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import unittest

import torch

from .alignment import continuation, generated


class Alignment(unittest.TestCase):
    def test_suffix(self):
        short = torch.arange(8)
        long = torch.tensor([90, 91, 92, 93, 94, 95, 96, 5, 6, 7])
        mask = torch.tensor([True, True, False, True, True, False, True, True])
        selected = continuation(short, long, mask, mask[-4:])
        self.assertEqual(short[selected].tolist(), [4, 5, 6, 7])
        with self.assertRaises(ValueError):
            continuation(short, long, mask, torch.ones(4, dtype=torch.bool))
        long[-1] += 1
        with self.assertRaises(ValueError):
            continuation(short, long, mask, mask[-4:])

    def test_all_and_suffix_only(self):
        ids = torch.arange(8)
        for positions in (ids, ids[5:]):
            origin = dict(prompt=6, model_tokens=3, positions=len(positions))
            mask = torch.ones(len(positions), dtype=torch.bool)
            selected = generated(origin, ids, positions, mask)
            self.assertEqual(positions[selected].tolist(), [5, 6, 7])
            with self.assertRaises(ValueError):
                generated(origin, ids, positions + 1, mask)
            mask[-3] = False
            with self.assertRaises(ValueError):
                generated(origin, ids, positions, mask)


if __name__ == "__main__":
    unittest.main()
