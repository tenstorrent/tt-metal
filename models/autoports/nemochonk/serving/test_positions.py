# SPDX-License-Identifier: Apache-2.0
"""Check paired per-position KL against the aggregate scorer."""

import io
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import torch

from ..reference.score import score
from ..report_positions import compare, describe
from .session import Case


class Positions(unittest.TestCase):
    def setUp(self):
        data = torch.arange(24)
        positions = data[3:]
        self.ref = {"positions": positions, "logits": torch.arange(84).float().view(21, 4).sin()}
        self.case = Case("synthetic", data, 3, data.remainder(4) != 0, self.ref)
        self.old = dict(self.ref, input_ids=data)
        self.new = dict(self.old, logits=self.ref["logits"].clone())
        self.new["logits"][1, 0] = 100  # Unscored
        self.new["logits"][14, 1] = 30

    def test_scored(self):
        rows, k, h = compare(self.case, [self.old, self.new])
        self.assertNotIn(1, rows.tolist())
        self.assertTrue(torch.equal(k[0], torch.zeros_like(k[0])))
        self.assertEqual(int(rows[k[1].argmax()]), 14)
        total = score(self.ref, self.new, self.case.mask)["all"]
        self.assertAlmostEqual(float(k[1].mean()), total["kl_mean"], places=12)
        self.assertAlmostEqual(float(k[1].quantile(0.95)), total["kl_p95"], places=12)
        self.assertAlmostEqual(float(h[1].mean()), total["top1"], places=12)
        log = io.StringIO()
        with redirect_stdout(log):
            self.assertFalse(describe(self.case, [Path("a"), Path("b")], [self.old, self.new], 1))
        self.assertIn("| b | 17 |", log.getvalue())
        self.assertIn("FAIL", log.getvalue())

    def test_invalid(self):
        for bad in (
            dict(self.new, input_ids=self.case.inputs.roll(1)),
            dict(self.new, positions=self.ref["positions"].flip(0)),
            dict(self.new, logits=self.new["logits"][:, :-1]),
            dict(self.new, logits=self.new["logits"] * float("nan")),
        ):
            with self.assertRaises(ValueError):
                compare(self.case, [self.old, bad])
        for mask in (self.case.mask.long(), self.case.mask[:-1], torch.zeros_like(self.case.mask)):
            with self.assertRaises(ValueError):
                compare(replace(self.case, mask=mask), [self.old, self.new])
