# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Reject missing or inconsistent teacher comparisons and failed resumptions."""

import json
import unittest

from ..tools.adapter_report import POPULATIONS, read, report


def sample():
    def score(n):
        return dict(n=n, top1=1, kl_mean=0.001, kl_p95=0.005)

    name = "agent_first"
    for label, counts in zip(("scores", "generated"), POPULATIONS[name][1:], strict=True):
        buckets = {f"{i*128}-{i*128+127}": score(n) for i, n in enumerate(counts, 9 - len(counts))}
        yield f"{name} {label} " + json.dumps(dict(overall=score(sum(counts)), buckets=buckets))
    yield f"{name} resume final max 0.0 prefill vs decode 0.0 resumed top 12"


class AdapterReport(unittest.TestCase):
    def test_accept(self):
        self.assertIn("| generated | all | 67 |", report(read(sample(), ["agent_first"])))

    def test_arc_tails(self):
        for case, start in (("cap1", 33946), ("cap2", 32892), ("wrong", 28161), ("pass", 17472)):
            left, full, chosen = POPULATIONS["agent_arc_" + case]
            self.assertEqual(full, chosen)
            self.assertEqual(sum(full), 512)
            self.assertEqual(left % 128, 0)
            self.assertEqual(left + 128 - full[0], start)
            self.assertEqual(left + 128 * (len(full) - 1) + full[-1], start + 512)

    def test_invalid(self):
        a, b, c = sample()
        for lines in (
            (a, b),
            (a, c),
            (a, b, b, c),
            (a, b.replace("896-1023", "0-127"), c),
            (a, b.replace("0.001", "0.02", 1), c),
            (a, b.replace("67", "66"), c),
            (a, b, c.replace("0.0", "1.0")),
        ):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                read(lines, ["agent_first"])
