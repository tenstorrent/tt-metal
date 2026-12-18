# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the diagnostic workload and planning model."""

import array
import json
import tempfile
import unittest
from pathlib import Path

from .check_turns import plan, verify
from .project_eval import Agents, delays, gpqa, interruptions, prefill, profile, step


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

    def test_interrupted_decode(self):
        result = interruptions(
            [
                dict(step="decode", active=1, context_min=123, context_max=123, start_ns=0),
                dict(step="prefill", ends=[140], final=[False], end_ns=500000),
                dict(step="prefill", ends=[141], final=[True], end_ns=1500000),
                dict(step="decode", active=2, context_min=124, context_max=141, start_ns=2000000),
                dict(step="prefill", ends=[237], final=[True], end_ns=12500000),
                dict(step="decode", active=1, context_min=237, context_max=237, start_ns=14000000),
            ]
        )
        self.assertEqual(result["interleaved_prefills"], 2)
        self.assertEqual(result["total_gap_ms"], 2)
        self.assertEqual(result["adjacent_ms"]["mean"], 1)
        with self.assertRaises(ValueError):
            interruptions([dict(step="prefill", ends=[140], final=[True], end_ns=0)])

    def test_delays(self):
        batch = [[(0.2, True, False), (0.1, False, True), (0.4, True, True)]]
        single = delays(batch, 1)
        self.assertEqual(single["first_decode_wait_s"]["maximum"], 0)
        self.assertEqual(single["extra_transitions"], 2)
        self.assertAlmostEqual(single["interrupted_s"], 0.5)
        double = delays(batch, 2)
        self.assertEqual(double["first_decode_wait_s"]["maximum"], 0.1)
        self.assertEqual(double["interrupted_s"], 0.4)
        self.assertEqual(double["extra_transitions"], 1)
        self.assertEqual(delays(batch, 4)["first_decode_wait_s"]["maximum"], 0.5)

    def test_wide_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = [
                "suffix " + json.dumps(dict(prefix=p, rows=r, seconds=r / 4096))
                for p in (4096, 32768)
                for r in (128, 512, 2048, 4096)
            ]
            (root / "output.log").write_text("\n".join(data))
            costs = profile(root, 4096)
            self.assertEqual(prefill(2050, 32768, costs), 1)
            tasks = [[(0, array.array("i", range(4096)), 3)]]
            result = Agents(tasks, 1, 1, count=1, chunk=4096, costs=costs).run()
            self.assertEqual(result["prefill_s"], 1)
            self.assertEqual(result["active_decode_s"], {1: result["decode_s"]})
            (root / "output.log").write_text("\n".join(data[:-1]))
            with self.assertRaisesRegex(ValueError, "Missing suffix"):
                profile(root, 4096)
            (root / "output.log").write_text("\n".join(data + data))
            with self.assertRaisesRegex(ValueError, "Invalid suffix"):
                profile(root, 4096)

    def test_intermediate_rows_and_64k_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                "suffix " + json.dumps(dict(prefix=p, rows=n, seconds=n * p / 65536))
                for p in (4096, 32768, 65536)
                for n in (128, 512, 1024, 2048, 4096)
            ]
            (root / "output.log").write_text("\n".join(rows))
            regular = profile(root, 2048)
            extra = profile(root, 2048, include_1024=True)
            self.assertNotIn(1024, regular)
            self.assertNotIn(4096, extra)
            self.assertEqual(prefill(513, 65536, regular), 2048)
            self.assertEqual(prefill(512, 65536, extra), 512)
            for n in range(513, 1025):
                self.assertEqual(prefill(n, 65536, extra), 1024)
            self.assertEqual(prefill(1024, 49152, extra), 768)
            self.assertEqual(prefill(1025, 65536, extra), 2048)
            self.assertEqual(prefill(1025, 131072, extra), 2048)

    def test_continuous_admission(self):
        result = gpqa([(128, 11), (128, 6), (128, 6)], 2)
        self.assertEqual(result["underfilled_tail_s"], 0)
        self.assertAlmostEqual(result["hours"] * 3600, 3 * prefill(128) + 5 * (step(2, 130.5) + step(2, 135.5)))
        self.assertEqual(result["peak_tokens"], 138 + 133 + 64)
