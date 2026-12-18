# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the served-speed grading convention and per-prompt floors."""

import unittest

import torch

from .grading import grade, report, roofline, unique_experts


class TestGrading(unittest.TestCase):
    limits = dict(tokens_per_s=200.0, ttft_s=0.1)

    def test_both_thresholds(self):
        self.assertEqual(grade(self.limits, 100, 0.2)["tier"], "COMPLETE")
        self.assertEqual(grade(self.limits, 100, 0.201)["tier"], "FUNCTIONAL")
        self.assertEqual(grade(self.limits, 20, 1)["tier"], "FUNCTIONAL")
        self.assertEqual(grade(self.limits, 19.9, 0.1)["tier"], "BELOW FUNCTIONAL")
        miss = grade(self.limits, 20.1, 1.01)["next_tier"]["FUNCTIONAL"]
        self.assertNotIn("minimum_tokens_per_s", miss)
        self.assertAlmostEqual(miss["reduce_ttft_s_by"], 0.01)

    def test_point(self):
        point = dict(users=1, length=128, outputs=128, mean_step_ms=10, mean_ttft_s=0.2)
        stats = report(point, self.limits)
        self.assertEqual(stats["grade"]["tier"], "COMPLETE")
        self.assertIn("ttft_max_union_share", stats)
        self.assertNotIn("ttft_share", stats)
        self.assertNotIn("grade", report(dict(point, users=2), self.limits))
        self.assertNotIn("grade", report(dict(point, outputs=64), self.limits))
        longer = report(dict(point, length=8192), self.limits)
        self.assertNotIn("grade", longer)
        self.assertIn("ttft_share", longer)

    def test_floors_follow_configured_pool_and_context(self):
        point = dict(users=1, length=8192, outputs=128, mean_step_ms=10, mean_ttft_s=5)
        small = report(dict(point, context=16384, kv_tokens=524288), self.limits)["floor"]
        sharded = report(dict(point, context=65536, kv_tokens=524288), self.limits)["floor"]
        compact = report(dict(point, context=65536, kv_tokens=819200), self.limits)["floor"]
        self.assertGreater(small["fpu_s"], sharded["fpu_s"])
        self.assertEqual(sharded["fpu_s"], compact["fpu_s"])
        self.assertGreater(sharded["decode_ms"], compact["decode_ms"])
        for length in (4096, 8192, 32768):
            self.assertEqual(roofline(length)["ttft_lower_s"], roofline(length)["ttft_max_union_s"])

    def test_gdp_physical_reader_width(self):
        from . import shadow

        self.assertEqual([shadow.columns(n) for n in (0, 1, 128, 129, 512, 4096)], [104284] * 3 + [81840] * 3)
        self.assertEqual(
            [shadow.columns(n, prefill_256=True) for n in (128, 129, 255, 256, 257)], [104284] * 4 + [81840]
        )
        for length in (128, 129, 512):
            point = dict(users=1, length=length, outputs=128, mean_step_ms=8, mean_ttft_s=0.07)
            control = report(point, self.limits)["floor"]
            mixed = report(dict(point, shadow_v=True), self.limits)["floor"]
            self.assertEqual(mixed["fpu_s"], control["fpu_s"])
            self.assertAlmostEqual(control["decode_ms"] - mixed["decode_ms"], 0.5865975)
            narrow = roofline(length, shadow_v=True, chunk=128)
            with_256 = report(dict(point, shadow_v=True, prefill_256=True), self.limits)["floor"]
            self.assertEqual(with_256, narrow if length <= 256 else mixed)
            self.assertAlmostEqual(
                mixed["ttft_max_union_s"] - narrow["ttft_max_union_s"], 0 if length <= 128 else 0.0001262475
            )

    def test_vocabulary_read_cost(self):
        point = dict(users=1, length=128, outputs=128, mean_step_ms=8, mean_ttft_s=0.07)
        control = report(point, self.limits)["floor"]
        smaller = report(dict(point, head_precision="bfp8"), self.limits)["floor"]
        saved_ms = 65536 * 3072 * (2 - 17 / 16) / 512e6
        self.assertAlmostEqual(control["decode_ms"] - smaller["decode_ms"], saved_ms)
        self.assertAlmostEqual(control["ttft_lower_s"] - smaller["ttft_lower_s"], 2 * saved_ms / 1000)
        self.assertEqual(control["fpu_s"], smaller["fpu_s"])

    def test_native_w1_only_on_decode(self):
        control, native = roofline(128), roofline(128, bfp8_w1=True)
        self.assertAlmostEqual(control["decode_ms"] - native["decode_ms"], 0.16128)
        self.assertAlmostEqual(control["ttft_lower_s"] - native["ttft_lower_s"], 0.00016128)

        point = dict(
            users=1,
            length=128,
            outputs=128,
            mean_step_ms=8,
            mean_ttft_s=0.07,
            bfp8_w1=True,
            batch_bfp8_w1=True,
            bfp8_shared_layers=24,
        )
        protected = report(point, self.limits)["floor"]
        self.assertAlmostEqual(control["decode_ms"] - protected["decode_ms"], 0.13824)
        self.assertAlmostEqual(control["ttft_lower_s"] - protected["ttft_lower_s"], 0.00013824)

    def test_split_expert_bytes(self):
        from .. import floors

        control, split = (roofline(128, [280], dual=dual) for dual in (False, True))
        saving = floors.EXPERT * 280 * (1088 - 896) / 1024 / floors.BANDWIDTH
        self.assertAlmostEqual(control["decode_ms"] - split["decode_ms"], 1000 * saving)
        self.assertAlmostEqual(control["ttft_lower_s"] - split["ttft_lower_s"], 2 * saving)
        self.assertEqual(control["fpu_s"], split["fpu_s"])

    def test_prompt_routes(self):
        ids = torch.arange(10).view(1, 1, 10).expand(128, 28, 10).clone()
        self.assertEqual(unique_experts(ids, 128), 280)
        ids[124:126, 2, -1] = 511
        self.assertEqual(unique_experts(ids, 128), 281)
        ids[127, 2, -1] = 8
        with self.assertRaises(ValueError):
            unique_experts(ids, 128)
        # 2048 rows span the transition from compute to memory bound.
        extremes = roofline(2048, [280, 28 * 512])
        self.assertAlmostEqual(extremes["ttft_s"], (extremes["ttft_lower_s"] + extremes["ttft_max_union_s"]) / 2)
