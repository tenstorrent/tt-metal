# SPDX-License-Identifier: Apache-2.0
"""Replay the plugin's prefill and decode counters on known event sequences."""

import unittest

from .interleave import predict, simulate


class Interleave(unittest.TestCase):
    def test_staggered_completion(self):
        # Prompt 0 followed by three steps. Prompt 1 then a pair of
        # decodes in one step (0 exits), then two more from user 1.
        # User 2 starts after that allowance ends.
        burst = [(0, 1, 1, n) for n in (5, 4, 2)]
        stats = simulate(burst, 1, 3, {1: 1, 2: 2})
        self.assertEqual(stats, dict(ttft_s=16 / 3, user_tps=8 / 11, elapsed_s=11, worst_gap_s=3, completion_s=9))

    def test_ordinary_decode_resets_counters(self):
        # The first job is in regular decode when a two-chunk job arrives.
        # Finish both chunks, then both requests finish in the same step.
        burst = [(0, 1, 1, 4), (2.5, 2, 4, 2)]
        stats = simulate(burst, 2, 2, {1: 1, 2: 2})
        self.assertEqual(stats, dict(ttft_s=2.75, user_tps=0.4, elapsed_s=9, worst_gap_s=6, completion_s=7.75))

    def test_solo_and_idle(self):
        self.assertEqual(predict(1, 8, 128, 2, 8, 4, {1: 0.125}), (4, 8, 19.875))
        stats = simulate([(7, 4, 2, 2), (12, 2, 1, 3)], 1, 4, {1: 1})
        self.assertEqual(stats, dict(ttft_s=1.5, user_tps=1, elapsed_s=8, worst_gap_s=1, completion_s=3))

    def test_validation(self):
        for burst in [[], [(0, 0, 1, 2)], [(0, 1, 1, 1)], [(1, 1, 1, 2), (0, 1, 1, 2)]]:
            with self.assertRaises(ValueError):
                simulate(burst, 1, 1, {1: 1})
        with self.assertRaises(ValueError):
            simulate([(0, 1, 1, 2)], 1, 0, {1: 1})
