# SPDX-License-Identifier: Apache-2.0
"""CPU-only consistency checks for the SWE workload planner."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from .project_pool import SUFFIX_MS, Call, Pool, Replay, backtest, observed, stress, summarize


class TestProjectedPool(unittest.TestCase):
    def test_extended_envelope(self):
        at_limit = [[(0.0, 245759, 1)]]
        with self.assertRaises(ValueError):
            Replay(at_limit, 1, 983040, count=1)
        with self.assertRaises(ValueError):
            Replay(at_limit, 1, 884736, count=1, extended=True)
        with self.assertRaises(ValueError):
            Replay(at_limit, 1, 983040, count=1, extended=True, slots=16)
        with self.assertRaises(ValueError):
            Replay([[(0.0, 245760, 1)]], 1, 983040, count=1, extended=True)
        with self.assertRaises(ValueError):
            Replay([[(0.0, 128, 16385)]], 1, 983040, count=1, extended=True)
        result = Replay(at_limit, 1, 983040, count=1, extended=True).run()
        self.assertEqual(result["prompt"], 245759)

    def test_guard_null_and_fifo(self):
        pool = Pool(2, 7 * 32, 4, True)
        self.assertEqual(pool.capacity, 8)
        # A returned 160-token sequence carries four reusable pages and
        # one private generated page. A new four-page prompt fits without
        # evicting the four reusable pages.
        old = Call(0, 0, 0, 128, 33, 0, position=160, emitted=33)
        pool.charge(5)
        pool.save(0, 128)
        pool.release(old)
        pool.charge(4)
        self.assertEqual(pool.retained, 4)
        pool.charge(1)
        self.assertEqual(pool.retained, 3)
        pool.charge(-5)
        # Its GDP snapshot needs the entire prompt. A shorter physical
        # prefix cannot satisfy the restore.
        stats = Counter()
        new = Call(0, 1, 0, 160, 2, 128)
        pool.admit(new, stats)
        self.assertEqual((new.position, stats["physical_loss"], stats["missed"]), (0, 32, 128))

    def test_split_and_reuse(self):
        calls = [(0, 47, 1), (0, 82, 1)]
        row = Replay([calls], 1, 128, count=1, host_ms=0).run()
        self.assertEqual((row["passes"], row["restored"], row["decode_steps"]), (4, 32, 0))
        self.assertAlmostEqual(row["wall_s"], 4 * SUFFIX_MS[128][0] / 1000)
        lengths = [[(0, 10000, 1)]]
        for chunk, passes in ((4096, 4), (2048, 6)):
            result = Replay(lengths, 1, 16384, count=1, chunk=chunk).run()
            self.assertEqual(result["passes"], passes)

    def test_wait_or_preempt(self):
        # Five usable pages. Two three-page inputs must serialize.
        serial = Replay([[(0, 96, 8)]], 2, 128, count=2).run()
        self.assertEqual(serial["waited"], 1)
        self.assertEqual(serial.get("preemptions", 0), 0)
        # Two two-page prompts fit. Both need the next page at once.
        mixed = Replay([[(0, 64, 40)]], 2, 128, count=2).run()
        self.assertEqual((mixed["preemptions"], mixed["replayed"]), (1, 1))
        self.assertEqual((mixed["output"], mixed["decode_tokens"]), (80, 77))
        self.assertLessEqual(mixed["peak"], 5 * 32)
        large = Replay([[(0, 64, 40)]], 2, 256, count=2).run()
        self.assertEqual(large.get("preemptions", 0), 0)
        self.assertLess(large["wall_s"], mixed["wall_s"])
        row = summarize([mixed, large])
        self.assertEqual((row["preempted_runs"], row["preemptions"]), (1, 0.5))

    def test_older_decode_may_need_generated_replay(self):
        # The second prompt arrives just after the first agent starts
        # decoding. TT appends that running decoder after the new row.
        tasks = [[(0, 64, 40)], [(0.11, 64, 40)]]
        row = Replay(tasks, 2, 128, count=2).run()
        self.assertEqual(row["preemptions"], 1)
        self.assertGreater(row["replayed"], 1)
        self.assertEqual((row["output"], row["decode_tokens"]), (80, 77))

    def test_pending_hit_pins_state(self):
        pool = Pool(2, 128, 1, True)
        old = Call(0, 0, 0, 64, 1, position=64, emitted=1, previous=0)
        pool.charge(2)
        pool.save(0, 64)
        pool.release(old)
        # Scheduler lookup happened before the capacity test.
        waiter = Call(0, 1, 0, 96, 5, 64)
        self.assertEqual(pool.lookup(waiter)[-1], 2)
        pool.save(1, 32)
        self.assertEqual(pool.cache.skipped, 1)
        pool.admit(waiter, Counter())
        self.assertEqual(waiter.position, 64)
        self.assertIn(waiter, pool.cache.pins)

    def test_consumed_helps_slow_agent(self):
        tasks = [[(0, 64 + n * 32, 2) for n in range(7)], [(0, 64, 2), (4, 96, 2)]]
        old, new = [Replay(tasks, 2, 4096, slots=3, count=2, consumed=b).run() for b in (False, True)]
        self.assertEqual((old["missed"], new["missed"]), (64, 0))
        self.assertEqual(old["physical_loss"], 0)
        self.assertEqual(old["output"], new["output"])

    def test_identical_when_not_pressured(self):
        tasks = [[(0, 128, 9)]]
        base = Replay(tasks, 8, 524288, count=8).run()
        self.assertEqual(base, Replay(tasks, 8, 884736, count=8, wide_scale=2).run())
        big = Replay(tasks, 16, 884736, count=16).run()
        slow = Replay(tasks, 16, 884736, count=16, wide_scale=2).run()
        self.assertEqual(slow["prefill_s"], big["prefill_s"])
        self.assertAlmostEqual(slow["decode_s"], 2 * big["decode_s"])

    def test_admission_constraints(self):
        for kwargs in (dict(slots=0), dict(chunk=256), dict(interleave=(0, 1)), dict(wide_scale=float("nan"))):
            with self.assertRaises(ValueError):
                Replay([[(0, 64, 8)]], 1, 1024, count=1, **kwargs)
        for n, o in ((131000, 128), (32, 16385), (32, 0)):
            with self.assertRaises(ValueError):
                Replay([[(0, n, o)]], 1, 262144, count=1)
        with patch(
            __package__ + ".project_pool.recorded_tasks", return_value=[[(0, range(64), 1), (1, range(1, 72), 1)]]
        ):
            with self.assertRaises(ValueError):
                observed(Path("unused"))

    def test_synthetic_is_bounded(self):
        tasks = stress([[(1, 1000, 2), (0, 2000, 1)]])
        self.assertEqual(len(tasks), 100)
        self.assertEqual(sum(map(len, tasks)), 5160)
        for task in tasks:
            self.assertLessEqual(len(task), 250)
            self.assertTrue(all(0 < out <= 16384 and n + out <= 100000 for _, n, out in task))
            self.assertTrue(all(x[1] < y[1] for x, y in zip(task, task[1:])))

    def test_inline_uses_identical_checkpoint_and_costs_one_less_trace(self):
        from .fit_pool import Fit

        tasks = [[(0, 127, 8), (0, 383, 2)]]
        fit = Fit([10.0] * 16 + [1.0] * 5, [50.0, 100.0, 150.0, 200.0, 400.0] + [0.0] * 5)
        a, b = [Replay(tasks, 1, 4096, count=1, fit=fit, inline=inline).run() for inline in (False, True)]
        self.assertEqual((a["restored"], b["restored"]), (96, 96))
        self.assertEqual((a["passes"], b["passes"], b["inline_passes"]), (4, 2, 2))
        self.assertAlmostEqual(a["wall_s"] - b["wall_s"], 0.100)
        c = Replay([[(0, 129, 2)]], 1, 4096, count=1, fit=fit, inline=True)
        self.assertAlmostEqual(c.price(16, 65536), 0.012)
        self.assertEqual(c.run()["passes"], 2)

    def test_fit_respects_physical_buckets(self):
        from .fit_pool import Fit, decode_row, pieces, prompt_row

        self.assertEqual(list(pieces(32, 288)), [(512, 32)])
        self.assertEqual(list(pieces(32, 193)), [(512, 32), (128, 192)])
        self.assertEqual(list(pieces(32, 193, True)), [(512, 32)])
        self.assertEqual(list(pieces(32, 161, True)), [(128, 32), (128, 160)])
        fit = Fit([10.0] * 16 + [1.0, 2.0, 3.0, 4.0, 5.0], [50.0, 100.0, 150.0, 200.0, 400.0] + [5.0] * 5)
        p = prompt_row([dict(starts=[0, 32768], ends=[4096, 32864])])
        self.assertAlmostEqual(p @ fit.prompt, 455.0)
        row = dict(active=11, bucket=16, context_max=98304)
        self.assertAlmostEqual(decode_row(row) @ fit.decode, fit.step(11, 98304) * 1000)
        for bad in [dict(bucket=8), dict(active=17), dict(active=0)]:
            with self.assertRaises(ValueError):
                decode_row(row | bad)
        with self.assertRaises(ValueError):
            Fit(fit.decode, [-1.0] * 10)
        with self.assertRaises(ValueError):
            prompt_row([dict(starts=[0], ends=[48], replayed_generated=8)])

    def test_reprice_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, offset in (("warm", 0), ("cold", 10)):
                times = [dict(start_ns=offset + i, end_ns=offset + i + 4) for i in (1, 3)]
                (root / (label + ".json")).write_text(json.dumps([times]))
            rows = [dict(step="prefill", start_ns=t, starts=[0], ends=[47]) for t in (3, 13)]
            (root / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = backtest(root)
            self.assertAlmostEqual(result["warm"]["observed_s"] * 1e9, 6)
            self.assertAlmostEqual(result["cold"]["observed_s"] * 1e9, 8)
            self.assertAlmostEqual(result["cold"]["projected_s"], (2 + 2 * SUFFIX_MS[128][0]) / 1000)
