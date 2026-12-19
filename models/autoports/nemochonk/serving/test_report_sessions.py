# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import torch

from .. import report_sessions as report
from .session import compare, fixed


class CompleteSessions(unittest.TestCase):
    def test_limits(self):
        total = dict(kl_mean=0.003, kl_p95=0.010, top1=0.97)
        self.assertTrue(report.within_bounds(196, total))
        for k, v in dict(kl_mean=0.00301, kl_p95=0.01001, top1=0.969).items():
            self.assertFalse(report.within_bounds(196, {**total, k: v}))
        self.assertTrue(report.within_bounds(33811, dict(total, top1=0.96)))
        self.assertFalse(report.within_bounds(33811, dict(total, top1=0.9599)))

    @patch.dict(report.SPANS, {"example": (32, 36, 3)})
    def test_reconstruction(self):
        ref = dict(positions=torch.arange(32, 36), logits=torch.eye(4))
        inputs = torch.arange(36)
        mask = inputs != 33
        case = fixed("example", dict(input_ids=inputs, score_mask=mask), ref, 4)
        value = compare(ref, ref, mask)
        entry = dict(fp32=value, restored=32, available=32, positions=4, cold=value)
        observed = dict(ref, input_ids=inputs)

        def check(data=observed, record=entry):
            return report.verify("example", case, data, record)

        self.assertEqual(check()["all"]["count"], 3)
        for bad in (
            dict(input_ids=inputs.roll(1)),
            dict(positions=ref["positions"].roll(1)),
            dict(logits=ref["logits"].roll(1, 0)),
        ):
            with self.assertRaises(ValueError):
                check(dict(observed, **bad))
        for change in (
            dict(restored=0),
            dict(positions=3),
            dict(cold=dict(value, exact_rows=3)),
            dict(accepted=dict(value, first_logit_mismatch=33)),
        ):
            with self.assertRaises(ValueError):
                check(record=dict(entry, **change))
