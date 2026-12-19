# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import unittest

from ..serving.timing import Event
from ..tools.sweep_report import cohort


class SweepTiming(unittest.TestCase):
    curves = {1: ([128, 4096], [10, 10]), 2: ([128, 4096], [15, 15])}

    def test_shared_prefill_wait(self):
        # First request already has a decode submission when the second
        # one prefills for two seconds. Both issue 127 steps in total.
        one = Event(0, 1, 0, 0, 128, 1, 1, 0)
        two = one._replace(bucket=2, active=2)
        prompt = one._replace(bucket=0, end=2_000_000_000)
        wait, decode = cohort([prompt, one, prompt, *([two] * 126), one], 2, self.curves)
        self.assertEqual(wait, 1)
        self.assertAlmostEqual(decode, 0.01 + 126 * 0.015)
        packed, decode = cohort([prompt, *([two] * 127)], 2, self.curves)
        self.assertEqual(packed, 0)
        self.assertAlmostEqual(decode, 127 * 0.015)

    def test_lost_active_row_and_wrong_count(self):
        one = Event(0, 1, 0, 0, 128, 1, 1, 0)
        two = one._replace(bucket=2, active=2)
        for inputs in ([two, one], [two] * 126, [one] * 127, [two] * 128):
            with self.assertRaises(ValueError):
                cohort(inputs, 2, self.curves)
