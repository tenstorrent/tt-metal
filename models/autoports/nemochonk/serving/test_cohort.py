# SPDX-License-Identifier: Apache-2.0
"""Compare bounded admissions to a step-by-step arrival and departure simulation."""

import random
import unittest
from types import SimpleNamespace

from .cohort import MAX_STEPS, SECONDS, Admission, Estimate, forecast, plan


def replay(prompts, outputs, limits):
    start, end, active = [], [], {}
    now = 0.0
    for i, (duration, n, steps) in enumerate(zip(prompts, outputs, limits, strict=True)):
        now += duration
        start.append(now)
        if n == 1:
            end.append(now)
        else:
            active[i] = n - 1
        if i == len(prompts) - 1:
            steps = max(active.values(), default=0)
        for _ in range(steps):
            if not active:
                break
            now += SECONDS[1 << (len(active) - 1).bit_length()]
            for k in list(active):
                active[k] -= 1
                if not active[k]:
                    del active[k]
                    end.append(now)
    assert not active
    return Estimate(sum(start) / len(start), sum(end) - sum(start), now, start[-1])


def request(i):
    return SimpleNamespace(
        request_id=str(i),
        num_output_tokens=0,
        num_output_placeholders=0,
        max_tokens=128,
        num_prompt_tokens=4096,
        num_computed_tokens=0,
        num_preemptions=0,
        is_prefill_chunk=False,
        status=SimpleNamespace(name="WAITING"),
    )


class Cohorts(unittest.TestCase):
    def test_replay(self):
        rng = random.Random(20261219)
        improved = 0
        for n in range(2, 17):
            for _ in range(24):
                lengths = [rng.randint(2048, 4096) for _ in range(n)]
                prompts = [0.096 + 0.0000795 * t for t in lengths]
                target = rng.randint(24, 160)
                outputs = [rng.randint((target + 1) // 2, target) for _ in lengths]
                limits = plan(lengths, outputs)
                if limits:
                    improved += 1
                    self.assertTrue(all(0 < steps <= MAX_STEPS for steps in limits))
                    base = replay(prompts, outputs, (16,) * n)
                    alt = replay(prompts, outputs, limits)
                    for name, value in vars(base).items():
                        self.assertLessEqual(getattr(alt, name), value + 1e-9)
                other = [rng.randint(1, MAX_STEPS) for _ in lengths]
                ref = replay(prompts, other, (16,) * n)
                model = forecast(prompts, other, (16,) * n)
                for name, value in vars(ref).items():
                    self.assertAlmostEqual(value, getattr(model, name), places=9)
        self.assertGreater(improved, 0)

    def test_guards(self):
        for k, cap in ((128, 128), (4097, 128), (4096, 512), (4096, 1)):
            self.assertFalse(plan([k] * 16, [cap] * 16))
        self.assertFalse(plan([4096] * 16, [16, 128] * 8))
        self.assertFalse(plan([4096, 1024] * 8, [64] * 16))
        self.assertFalse(plan([4096] * 17, [64] * 17))

    def test_admission(self):
        q = [request(i) for i in range(16)]
        q[0].num_output_placeholders = 1
        a = Admission()
        self.assertEqual(a.allowance(q[:1], q[1:], 16, 0), 2)
        self.assertEqual(a.allowance(q[:1], q[1:], 16, 1), 2)
        self.assertEqual(a.allowance(q[:8], q[8:], 16, 0), 127)
        for issued in range(1, 127):
            self.assertEqual(a.allowance(q[7:8], q[8:], 16, issued), 127)
        self.assertEqual(a.allowance(q[8:9], q[9:], 16, 0), 2)
        self.assertEqual(a.allowance(q[8:10], q[10:][::-1], 16, 0), 16)
        self.assertEqual(a.allowance(q[:1], q[1:], 8, 0), 8)
        for field in ("num_preemptions", "is_prefill_chunk"):
            setattr(q[0], field, 1)
            self.assertEqual(a.allowance(q[:1], q[1:], 16, 0), 16)
            setattr(q[0], field, 0)
        q[-1].num_computed_tokens = 1
        self.assertEqual(a.allowance(q[:1], q[1:], 16, 0), 16)
