# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import unittest

import torch

from ..tools.long_errors import analyze


class TestLongErrors(unittest.TestCase):
    def test_ranks_mask_and_kl_shares(self):
        offsets = torch.arange(-1, 129)
        mask = torch.ones_like(offsets, dtype=torch.bool)
        mask[2] = False
        gold = torch.tensor([[3.0, 2.0, 1.0]]).repeat(len(mask), 1)
        tt = gold.clone()
        tt[[0, 1, 2, 128, 129]] = torch.tensor([2.0, 1.0, 3.0])
        result = analyze(gold, tt, offsets, mask)
        self.assertEqual(result["count"], 129)
        self.assertEqual([e["offset"] for e in result["errors"]], [-1, 0, 127, 128])
        self.assertEqual(result["errors"][0]["tt_rank_in_fp32"], 3)
        self.assertEqual(result["errors"][0]["fp32_rank_in_tt"], 2)
        self.assertEqual(result["errors"][0]["fp32_gap"], 2.0)
        self.assertAlmostEqual(result["kl_share_disagreements"], 1.0)
        self.assertAlmostEqual(result["kl_share_first_128"], 0.5)
        self.assertAlmostEqual(result["mean_kl_agreement"], 0.0)

    def test_tie_and_empty_groups(self):
        gold, tt = torch.zeros(1, 2), torch.tensor([[0.0, 1.0]])
        offsets, mask = torch.tensor([-1]), torch.tensor([True])
        self.assertIsNone(analyze(gold, gold, offsets, mask)["kl_share_first_128"])
        result = analyze(gold, tt, offsets, mask)
        self.assertEqual(result["errors"][0]["tt_rank_in_fp32"], 1)
        self.assertIsNone(result["mean_kl_agreement"])
        with self.assertRaises(ValueError):
            analyze(gold, tt, offsets + 1, mask)
        with self.assertRaises(ValueError):
            analyze(gold, tt, offsets, ~mask)
        with self.assertRaises(ValueError):
            analyze(gold, tt * float("nan"), offsets, mask)
