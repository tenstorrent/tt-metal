# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Confirm one first-token event per request and one ITL event per further token."""

import unittest

from ..serving.speed import report_delta


class TestSpeedCounters(unittest.TestCase):
    def test_interval(self):
        names = (
            "time_to_first_token_seconds_count",
            "time_to_first_token_seconds_sum",
            "inter_token_latency_seconds_count",
            "inter_token_latency_seconds_sum",
            "num_preemptions_total",
        )
        before = {"vllm:" + name: 120 for name in names}
        after = {k: 120 + n for k, n in zip(before, (12, 9, 1524, 15.24, 0))}
        result = dict(batch=4, length=4096, output=128)
        observed = report_delta(before, after, result, 3)
        self.assertEqual(observed["ttft"], 0.75)
        self.assertAlmostEqual(observed["tpot"], 0.01)
        self.assertEqual(observed["num_preemptions_total"], 0)
        for key in names[::2][:2]:
            with self.assertRaises(ValueError):
                report_delta(before, {**after, "vllm:" + key: after["vllm:" + key] + 1}, result, 3)
