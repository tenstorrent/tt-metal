# SPDX-License-Identifier: Apache-2.0
"""Exercise admission under the same hidden-row contract as the TT scheduler."""

import unittest
from types import SimpleNamespace as Row
from unittest.mock import patch

from ..tt.cache_size import feature_flags
from . import launch
from .profiles import CONVERSATION, EXTENDED, MILLION, STANDARD
from .reserve import ReserveAdmissions


class Manager:
    watermark_blocks = 0

    def allocate_slots(self, request, tokens, *, has_scheduled_reqs=True):
        if tokens < 0:
            raise RuntimeError("simulated failure")
        return (request, tokens, has_scheduled_reqs, self.watermark_blocks)


class HiddenDecodes:
    max_model_len = 245760

    def __init__(self, *rows):
        self.kv_cache_manager = Manager()
        self.running = list(rows)

    def _schedule_prefill_only(self):
        saved = self.running
        self.running = [r for r in saved if r.is_prefill_chunk]
        try:
            return self.probe()
        finally:
            self.running = saved

    def admit(self, tokens=1):
        return self.kv_cache_manager.allocate_slots("next", tokens, has_scheduled_reqs=bool(self.running))


class Scheduler(ReserveAdmissions, HiddenDecodes):
    pass


def decode(prompt, cap, emitted=0, partial=False):
    return Row(num_prompt_tokens=prompt, num_tokens=prompt + emitted, max_tokens=cap, is_prefill_chunk=partial)


class TestReserve(unittest.TestCase):
    def test_usable_capacity(self):
        # All 16 prompts are one token before a page boundary. Each
        # existing row can allocate at most four more pages.
        rows = [decode(245631, 129)] + [decode(49023, 129) for _ in range(14)]
        for count in range(16):
            sched = Scheduler(*rows[:count])
            sched.probe = sched.admit
            self.assertEqual(sched._schedule_prefill_only(), ("next", 1, bool(count), count * 4))

    def test_continuation_and_admission(self):
        sched = Scheduler(decode(32, 97, 33), decode(245727, 7000, partial=True))

        def probe():
            self.assertEqual(sched.kv_cache_manager.allocate_slots("running", 8), ("running", 8, True, 0))
            self.assertEqual(sched.admit(), ("next", 1, True, 3))
            sched.running.append(decode(32, 65536))
            return sched.admit()

        sched.probe = probe
        self.assertEqual(sched._schedule_prefill_only(), ("next", 1, True, 1536))
        self.assertEqual(sched.kv_cache_manager.watermark_blocks, 0)

    def test_restore_on_error(self):
        sched = Scheduler(decode(96, 8192))
        manager = sched.kv_cache_manager
        manager.watermark_blocks = 17
        sched.probe = lambda: sched.admit(-1)
        with self.assertRaises(RuntimeError):
            sched._schedule_prefill_only()
        self.assertIs(sched.kv_cache_manager, manager)
        self.assertEqual(manager.watermark_blocks, 17)

    def test_cli(self):
        for profile in (CONVERSATION, EXTENDED):
            config = launch.options(profile.server(baseline=True) + ["--prefix-reserve"])
            self.assertIn("--prefix-reserve", feature_flags(config))
            self.assertFalse(launch.options(profile.server(baseline=True)).prefix_reserve)
        for profile in (STANDARD, MILLION):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                launch.options(profile.server(baseline=True) + ["--prefix-reserve"])
