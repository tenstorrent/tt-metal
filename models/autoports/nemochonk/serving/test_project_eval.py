# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the diagnostic workload and planning model."""

import array
import unittest

from .check_turns import plan, verify
from .project_eval import Agents, gpqa, prefill, step


class TestReplay(unittest.TestCase):
    def test_turns(self):
        turns = [dict(prompt=list(range(n))) for n in (62, 119, 200)]
        waves = plan(turns, 8, 256, 24)
        self.assertEqual(waves[1][0][0], turns[1]["prompt"])
        self.assertEqual([s for _, _, s in waves[1]], [32, 32] + [64] * 6)

        def replies(cached):
            return [
                [dict(prompt_sha256=str(p), tokens=[1] * n, cached=s if cached else 0) for p, n, s in wave]
                for wave in waves
            ]

        warm, cold = replies(True), replies(False)
        self.assertEqual(verify(waves, warm, cold), sum(s for wave in waves for p, n, s in wave))
        warm[1][3]["cached"] = 0
        with self.assertRaises(AssertionError):
            verify(waves, warm, cold)
        warm = replies(True)
        cold[1][3]["tokens"][0] = 7
        with self.assertRaises(AssertionError):
            verify(waves, warm, cold)
        with self.assertRaises(ValueError):
            plan([turns[0], dict(prompt=[1] * 119)], 8, 256, 24)

    def test_finite_slots(self):
        tasks = [[(0.01, array.array("i", range(n)), 10) for n in (62, 131, 202, 259)]]
        full = Agents(tasks, 4, 8, count=4).run()
        self.assertEqual(full["restored"], 4 * (32 + 128 + 192))
        self.assertEqual(full["lost_hits"], 0)
        self.assertEqual(full["output"], 160)
        self.assertEqual(full, Agents(tasks, 4, 8, count=4).run())
        tight = Agents(tasks, 4, 2, count=4).run()
        self.assertGreater(tight["lost_hits"], 0)
        self.assertEqual(tight["output"], full["output"])

    def test_continuous_admission(self):
        result = gpqa([(128, 11), (128, 6), (128, 6)], 2)
        self.assertEqual(result["underfilled_tail_s"], 0)
        self.assertAlmostEqual(result["hours"] * 3600, 3 * prefill(128) + 5 * (step(2, 130.5) + step(2, 135.5)))
        self.assertEqual(result["peak_tokens"], 138 + 133 + 64)
