# SPDX-License-Identifier: Apache-2.0
"""Independent invariants of the extended pool capacity check."""

import copy
import unittest

from .check_capacity import prompts, verify


class Capacity(unittest.TestCase):
    def test_limits(self):
        batch = prompts(range(245760))
        self.assertEqual(list(map(len, batch)), [245631] + [49023] * 15)
        self.assertEqual(sum(len(s) for s in batch), 980976)
        with self.assertRaises(ValueError):
            prompts(range(245759))
        with self.assertRaises(ValueError):
            prompts([1] * 245760)

    def test_counters(self):
        cold = [
            dict(prompt_length=n, cached=0, prompt_sha256=str(i), tokens=list(range(129)))
            for i, n in enumerate([245631] + [49023] * 15)
        ]
        hot = [dict(x, cached=x["prompt_length"] - 31) for x in cold]
        values = dict(
            decode_buckets={16: 120},
            restored_prompt_tokens=980480,
            computed_prompt_tokens=981472,
            device_first_tokens=32,
            resident_steps=1024,
            host_steps=0,
            host_first_tokens=0,
        )
        verify(cold, hot, values, 16, 0)
        for name, value in values.items():
            bad = dict(values)
            bad[name] = {16: 0} if isinstance(value, dict) else int(not value)
            with self.assertRaises(AssertionError):
                verify(cold, hot, bad, 16, 0)
        for peak, preemptions in ((15, 0), (16, 1), (16, None)):
            with self.assertRaises(AssertionError):
                verify(cold, hot, values, peak, preemptions)
        for n in range(16):
            changed = copy.deepcopy(hot)
            changed[n]["tokens"][-1] += 1
            with self.assertRaises(AssertionError):
                verify(cold, changed, values, 16, 0)
            with self.assertRaises(AssertionError):
                verify(cold, hot[:n] + [cold[n]] + hot[n + 1 :], values, 16, 0)
