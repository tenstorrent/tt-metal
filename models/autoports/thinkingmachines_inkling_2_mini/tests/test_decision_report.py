# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import unittest

import torch

from ..tools.decision_report import decisions, summary


class TestDecisions(unittest.TestCase):
    def test_ties_edges_and_previous_build(self):
        gold = torch.tensor([[0.0, 0.0], [0.5, 0.25], [1.0, 0.0], [1.0, -1.0], [1.0, -3.0]])
        scores = gold.clone()
        scores[[0, 1, 2, 4], 1] = 2.0
        old = gold.clone()
        old[[1, 3], 1] = 3.0
        mask = torch.tensor([True, True, True, True, False])
        self.assertEqual(summary(mask, *decisions(gold, scores, old)), ["4", "3", "1/1", "1/1", "1/2", "1", "2", "1"])
        self.assertEqual(summary(mask, *decisions(gold, old))[-3:], ["—"] * 3)

    def test_nonfinite_and_invalid_shapes(self):
        gold = torch.eye(17)
        other = gold.clone()
        other[-1, -1] = float("nan")
        with self.assertRaises(ValueError):
            decisions(gold, gold, other)
        with self.assertRaises(ValueError):
            decisions(gold, gold[:, :-1])
        with self.assertRaises(ValueError):
            summary(torch.zeros(17, dtype=torch.bool), *decisions(gold, gold))
