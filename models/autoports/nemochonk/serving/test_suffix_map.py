# SPDX-License-Identifier: Apache-2.0
"""Reference rows must use the same absolute positions as the teacher replay."""

import unittest

import torch

from ..reference.trace_diff import layer_rows


class SuffixMapTest(unittest.TestCase):
    def test_full_and_suffix(self):
        observations = {34319: 0.1, 33811: 0.08, 34011: 0.04}
        rows = torch.arange(33811, 34323)
        self.assertEqual(layer_rows({}, observations).tolist(), list(observations))
        ix = layer_rows(dict(positions=rows), observations)
        self.assertEqual(ix.tolist(), [508, 0, 200])
        self.assertEqual(rows[ix].tolist(), list(observations))

    def test_invalid_suffix(self):
        for pos in ([-1, 1], [1, 1], [2, 1], [], [1.0, 2.0], [[1], [2]]):
            with self.assertRaises(ValueError):
                layer_rows(dict(positions=torch.tensor(pos)), [1])
        for observations in ([], [-1], [0], [2], [4], [3, 2], [2, 1]):
            with self.assertRaises(ValueError):
                layer_rows(dict(positions=torch.tensor([1, 3])), observations)
