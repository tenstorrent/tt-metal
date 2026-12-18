# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the prompt timing protocol."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import torch

from .compare_prompt import compare, schedules


class Runtime:
    def __init__(self):
        self.live = set()
        self.traces = []

    def capture(self, op):
        self.live.add(op)
        return op

    def sync(self):
        pass

    def replay(self, trace):
        self.traces.append(trace)
        trace()

    def release(self, trace):
        self.live.remove(trace)


class ComparePrompt(unittest.TestCase):
    def trial(self, layer, damage=None):
        runtime = Runtime()
        data = [torch.tensor([0.0]) for _ in range(4)]

        def build(settings):
            def op():
                self.assertIn(settings, schedules().values())
                if damage and "lane_plan" in settings:
                    damage(data)

            return op

        def read():
            return [x.clone() for x in data]

        def control():
            self.assertFalse(runtime.live)

        try:
            with redirect_stdout(StringIO()):
                times = compare(runtime, control, build, read, 3, layer)
        finally:
            self.assertFalse(runtime.live)
        self.assertEqual(runtime.traces.count(control), 8)
        self.assertEqual(len(runtime.traces), 4 * len(times))
        return list(times)

    def test_order(self):
        plan = list(schedules())
        self.assertEqual(self.trial(5), ["first", *plan, "last"])
        self.assertEqual(self.trial(27), ["first", *reversed(plan), "last"])

    def test_negative_zero(self):
        with self.assertRaisesRegex(ValueError, "rank 3"):
            self.trial(5, lambda data: data[3].fill_(-0.0))

    def test_rank(self):
        with self.assertRaisesRegex(ValueError, "4 ranks"):
            self.trial(27, lambda data: data.pop() if len(data) == 4 else None)
