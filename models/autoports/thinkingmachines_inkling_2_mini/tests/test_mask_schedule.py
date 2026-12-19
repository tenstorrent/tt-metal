# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Expert coefficient order is invariant across batch sizes."""

import unittest

from ..tt.decoder.variants import schedule, visit_schedule


class TestMaskSchedule(unittest.TestCase):
    base = ("INK_MOE_PLANES", "INK_MOE_LOW_X", "INK_MOE_LOW_A", "INK_MOE_CACHE", "INK_MOE_AHEAD", "INK_MOE_MASK_LOW")
    opt = ("INK_MOE_WEIGHT_MASK", "INK_MOE_MASK_BATCH")

    def test_inputs_and_weights(self):
        for extra in ((), self.opt[:1], self.opt):
            flags = self.base + extra
            self.assertEqual(schedule(flags, 1), self.base)
            for rows in range(2, 17):
                self.assertEqual(schedule(flags, rows), flags)

    def test_requirements(self):
        for flag in self.base:
            with self.assertRaises(ValueError):
                schedule(tuple(f for f in self.base if f != flag) + self.opt, 16)
        for flags in (self.opt[1:], self.opt + ("INK_MOE_FINE_A",)):
            with self.assertRaises(ValueError):
                schedule(self.base + flags, 1)

    def test_separate_low(self):
        extra = ("INK_MOE_WEIGHT_MASK", "INK_MOE_SEPARATE_LOW", "INK_MOE_WIDE_LOAD")
        flags = self.base[:-1] + extra
        self.assertEqual(schedule(flags, 1), self.base[:-1])
        split = ("INK_PAIR_FOUR", "INK_LIGHT_LATE", "INKLING_FIXED_SPLITS", "INKLING_FP16_KV")
        for rows in range(2, 17):
            self.assertEqual(schedule(flags, rows), flags)
            self.assertEqual(visit_schedule(schedule(flags + split, rows), 24), self.base[1:3] + split)
        for flag in flags[:-1]:
            with self.assertRaises(ValueError):
                schedule(tuple(f for f in flags if f != flag), 1)
        for conflict in ("INK_MOE_MASK_LOW", "INK_MOE_FINE_A"):
            with self.assertRaises(ValueError):
                schedule(flags + (conflict,), 16)
        with self.assertRaises(ValueError):
            schedule(self.base + ("INK_MOE_WIDE_LOAD",), 16)

    def test_late(self):
        flags = ("INK_PAIR_FOUR", "INK_LIGHT_LATE", "INKLING_FIXED_SPLITS", "INKLING_FP16_KV")
        for rows in (1, 16):
            early = schedule(self.base + self.opt + flags, rows)
            self.assertEqual(visit_schedule(early, 23), early)
            self.assertEqual(visit_schedule(early, 24), self.base[1:3] + flags)
