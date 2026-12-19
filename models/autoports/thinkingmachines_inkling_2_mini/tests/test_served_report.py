# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check worker/client reconciliation and 1M mixed-cache rooflines without a TT runtime."""

import io
import unittest
from contextlib import redirect_stdout

from ..tools.served_report import FIRST_MS, TOKENS_PER_SECOND, audit, floors, render, tier
from ..tt.roofline import GBPS, decode


class ServedReport(unittest.TestCase):
    def setUp(self):
        self.lines = [
            *(f"speed trial {i} batch 1 length 128 total 50 ttft [0.2]" for i in range(3)),
            'served {"batch":1,"length":128,"output":128,"user":60,"ttft":0.2,"total_decode":60,"total_including_prefill":50}',
            'served engine 1 128 {"ttft":0.19,"tpot":0.016,"prompt_tokens_total":384,"generation_tokens_total":384}',
            "speed sampling 1 128 {'host':1,'full':380,'filtered':0,'prefill_tokens':384}",
        ]

    def test_report(self):
        with redirect_stdout(io.StringIO()) as dst:
            render(audit(self.lines))
        self.assertIn("**FUNCTIONAL**", dst.getvalue())
        self.assertIn("1/381", dst.getvalue())
        self.assertEqual(tier(TOKENS_PER_SECOND / 2, 2 * FIRST_MS), "COMPLETE")
        self.assertEqual(tier(TOKENS_PER_SECOND / 2, 11 * FIRST_MS), "Below FUNCTIONAL")
        self.assertEqual(tier(0, 1), "Below FUNCTIONAL")

    def test_missing_or_wrong(self):
        for i in range(len(self.lines)):
            with self.assertRaises(ValueError):
                audit(self.lines[:i] + self.lines[i + 1 :])
        for i, old, new in ((2, "0.2", "0.22"), (3, '"user":60', '"user":55'), (4, "384", "385"), (5, "384", "383")):
            bad = self.lines.copy()
            bad[i] = bad[i].replace(old, new)
            with self.assertRaises(ValueError):
                audit(bad)

    def test_cache_payload(self):
        for n in (128, 2048, 4096, 8192, 32768, 1048448):
            step, first = floors(n)
            self.assertGreater(first, step)
            for expanded in (6, 12, 18):
                needed = decode(
                    1,
                    n,
                    scaled=True,
                    float_ring=True,
                    paired_visits=48 - expanded,
                    byte_kv=True,
                    expanded_prefix=expanded,
                )
                self.assertEqual(step, needed.total() / (GBPS * 1e6))
