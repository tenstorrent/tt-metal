# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import torch

from .. import report_sessions as report
from .session import compare, fixed


class CompleteSessions(unittest.TestCase):
    def test_tool_causal_identity(self):
        x = torch.arange(324)
        y = torch.arange(916)
        y[259] += 1
        a = dict(input_ids=x, positions=x[196:], logits=torch.zeros(128, 3))
        b = dict(input_ids=y, positions=torch.arange(196, 916), logits=torch.zeros(720, 3))
        self.assertEqual(report.common_tool_decisions(a, b), 259)
        for i in (258, 259):
            z = y.clone()
            z[i] += 1 if i == 258 else -1
            with self.assertRaises(ValueError):
                report.common_tool_decisions(a, dict(b, input_ids=z))
        with self.assertRaises(ValueError):
            report.common_tool_decisions(a, dict(b, positions=torch.arange(197, 917)))
        b["logits"][63] = 1
        self.assertEqual(report.common_tool_decisions(a, b), 259)
        b["logits"][62, 1] = -0.0
        with self.assertRaises(ValueError):
            report.common_tool_decisions(a, b)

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


class ExtendedHorizon(unittest.TestCase):
    def test_terminal_prompt(self):
        from dataclasses import replace

        from .session import horizon_tail

        positions = torch.arange(245248, 245760)
        tokens = torch.arange(245760)
        mask = (tokens < 245300) | (tokens >= 245330)
        x = torch.zeros(1).expand(512, 262144)
        case = fixed("long_245248", dict(input_ids=tokens, score_mask=mask), dict(positions=positions, logits=x), 512)
        end = horizon_tail(case)
        self.assertEqual((len(end.prompt), end.start, len(end.inputs)), (245631, 245630, 245760))
        self.assertIs(end.inputs, case.inputs)
        self.assertIs(end.mask, case.mask)
        self.assertTrue(torch.equal(end.reference["positions"], positions[-130:]))
        self.assertEqual(end.reference["logits"].shape, (130, 262144))
        for bad in (
            replace(case, name="other"),
            replace(case, start=245630),
            replace(case, inputs=tokens[1:]),
            replace(case, mask=mask.roll(350)),
            replace(case, reference=dict(case.reference, positions=positions + 1)),
        ):
            with self.assertRaises(ValueError):
                horizon_tail(bad)

    def test_bucket_coverage(self):
        from ..report_horizon import coverage

        start = 245248
        items = [dict(active=n, start=start, final=245759, rows=list(range(n)), exact=512) for n in (2, 4, 8, 9, 16)]
        self.assertEqual(coverage(items, start), 2560)
        for bad in (items[1:], items[::-1], items + items[:1], items[:3] + items[4:]):
            with self.assertRaises(ValueError):
                coverage(bad, start)
        for bad in (dict(rows=[0, 0]), dict(start=start + 1), dict(final=245758), dict(exact=511), dict(active=3)):
            with self.assertRaises(ValueError):
                coverage([dict(items[0], **bad), *items[1:]], start)

    def test_tail(self):
        from ..report_horizon import tail

        positions = torch.arange(245248, 245760)
        x = torch.zeros(1, dtype=torch.float32).expand(512, 262144)
        data = dict(positions=positions, logits=x)
        self.assertTrue(torch.equal(tail(data, 245630)["positions"], positions[-130:]))
        for bad in (
            dict(positions=positions.flip(0)),
            dict(logits=x[:, :-1]),
            dict(logits=torch.zeros(1, dtype=torch.bfloat16).expand_as(x)),
        ):
            with self.assertRaises(ValueError):
                tail(dict(data, **bad), 245630)
