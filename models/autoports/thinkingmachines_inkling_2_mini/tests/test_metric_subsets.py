# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import unittest

import torch

from ..reference.metrics import compare


class SubsetChecks(unittest.TestCase):
    def test_subset_equivalence(self):
        rng = torch.Generator().manual_seed(43)
        x, y = torch.randn((2, 111, 257), generator=rng)
        pos = torch.arange(len(x)) + 117
        mask = pos % 9 != 0
        groups = dict(prompt=mask & (pos < 200), generated=mask & (pos >= 200))
        result = compare(x, y, pos, mask, subsets=groups)
        for key, chosen in groups.items():
            self.assertEqual(result.pop(key), compare(x, y, pos, chosen)["overall"])
        self.assertEqual(result, compare(x, y, pos, mask))
        for invalid in ({"x": ~mask}, {"x": torch.zeros_like(mask)}, {"buckets": mask}, {"x": pos}):
            with self.assertRaises(ValueError):
                compare(x, y, pos, mask, subsets=invalid)
        y[0, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            compare(x, y, pos, mask, subsets=groups)
