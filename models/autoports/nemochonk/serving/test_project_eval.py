# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the diagnostic workload and planning model."""

import array
import json
import tempfile
import unittest
from pathlib import Path

from .check_turns import plan, verify
from .project_eval import (
    Agents,
    RetainedPages,
    account_rejections,
    concurrent_tasks,
    delays,
    gpqa,
    interruptions,
    prefill,
    profile,
    scaled_prompts,
    step,
)


class TestReplay(unittest.TestCase):
    def test_terminal_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "swe100"

            def save(path, data):
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(json.dumps(data))

            save(root / "server.json", dict(flags=["--context", "1024"]))
            save(folder / "agent_dataset/test.json", [dict(instance_id="a", problem_statement="broken interface")])
            save(
                folder / "agent/a/a.traj.json", dict(info=dict(exit_status="ContextWindowExceededError", submission=""))
            )
            path = root / "replies" / "bad.body"
            save(path.with_suffix(".timing"), dict(start_ns=202, end_ns=220))
            save(path.with_suffix(".request"), dict(messages=[dict(role="user", content="Fix broken interface")]))
            error = dict(
                type="BadRequestError",
                code=400,
                param="input_tokens",
                message=(
                    "This model's maximum context length is 1024 tokens. However, your prompt contains 1111 input tokens, "
                    "which exceeds this limit even without any output tokens. Please reduce the length of the input prompt. "
                    "(parameter=input_tokens, value=1111)"
                ),
            )
            save(path, dict(error=error))
            spans = [dict(id="1", start=120, end=200, sidecar=True), dict(id=None, start=202, end=220, sidecar=True)]
            rows = [
                dict(id="1", task="a"),
                dict(id=None, task="a", body="bad.body", flags=["api_error"], prompt=None, output=None, finish=None),
            ]
            self.assertEqual(account_rejections(root, folder, rows, spans)[0]["prompt"], 1111)
            for a, b in ((rows[:1], spans), (rows, spans[:1]), (rows + rows[-1:], spans), (rows, spans + spans[-1:])):
                with self.assertRaises(ValueError):
                    account_rejections(root, folder, a, b)
            for k, v in (("type", "server"), ("code", 500), ("param", "model"), ("message", "blocked")):
                save(path, dict(error={**error, k: v}))
                with self.assertRaises(ValueError):
                    account_rejections(root, folder, rows, spans)
            save(path, dict(error=error))
            spans[0]["end"] = 203
            with self.assertRaises(ValueError):
                account_rejections(root, folder, rows, spans)

    def test_concurrent_task_replay(self):
        account = dict(start_ns=100, end_ns=220)
        manifest = dict(workers=2, tasks=[dict(id=x) for x in "abc"])
        turns = [("a", 102, 132), ("b", 107, 140), ("a", 145, 195), ("c", 159, 210)]
        rows = [dict(id=str(i), task=x, prompt=2, output=1) for i, (x, _, _) in enumerate(turns)]
        spans = [dict(id=str(i), start=s, end=e, sidecar=True) for i, (_, s, e) in enumerate(turns)]
        tokens = [dict(id=r["id"], prompt=[1, i], outputs=[[15]]) for i, r in enumerate(rows)]

        def replay():
            return concurrent_tasks(account, manifest, rows, list(reversed(spans)), reversed(tokens))

        traces = replay()
        self.assertEqual([[r[1][1] for r in task] for task in traces], [[0, 2], [1], [3]])
        self.assertEqual([[round(r[0] * 1e9) for r in task] for task in traces], [[2, 13], [7], [19]])
        for obj, k, bad in [
            (tokens[0], "prompt", [0, 262144]),
            (tokens[2], "outputs", [[1, 2]]),
            (tokens[1], "id", "2"),
            (tokens[0], "id", "missing"),
            (rows[1], "task", "c"),
            (rows[1], "id", "0"),
            (spans[0], "sidecar", False),
            (spans[2], "start", 130),
            (manifest, "workers", 1),
        ]:
            old = obj[k]
            obj[k] = bad
            with self.subTest(field=k, value=bad), self.assertRaises(ValueError):
                replay()
            obj[k] = old

    def test_calibration(self):
        from .project_eval import STEP_MS, calibrated_steps

        def group(active, n, delay):
            return [
                dict(
                    step="decode",
                    bucket=4,
                    active=active,
                    host=False,
                    reload=False,
                    context_max=128,
                    start_ns=i * delay * 1000000,
                )
                for i in range(n)
            ]

        full = group(4, 80, 10)
        base, evidence = calibrated_steps(full, group(3, 95, 8))
        self.assertAlmostEqual(base[4], 10)
        self.assertEqual(evidence[4]["intervals"], 77)
        self.assertEqual(base[2], STEP_MS[2])
        for bad in (list(reversed(full)), group(8, 5, 4)):
            with self.assertRaises(ValueError):
                calibrated_steps(bad)
        base, evidence = calibrated_steps(group(3, 45, 8) + [dict(step="prefill")] + group(3, 35, 8))
        self.assertAlmostEqual(base[4], 8)
        self.assertEqual(evidence[4]["intervals"], 74)
        self.assertLess(gpqa([(8, 1024)] * 4, 4, base)["hours"], gpqa([(8, 1024)] * 4, 4)["hours"])

    def test_turns(self):
        turns = [dict(prompt=list(range(n))) for n in (62, 119, 200)]
        waves = plan(turns, 8, 256, 24)
        self.assertEqual(waves[1][0][0], turns[1]["prompt"])
        self.assertEqual([s for _, _, s in waves[1]], [32, 32] + [64] * 6)

        def replies(cached):
            return [
                [dict(prompt_sha256=str(p), tokens=[1] * n, cached=s if cached else 0) for p, n, s in wave]
                for wave in waves
            ]

        warm, cold = replies(True), replies(False)
        self.assertEqual(verify(waves, warm, cold), sum(s for wave in waves for p, n, s in wave))
        warm[1][3]["cached"] = 0
        with self.assertRaises(AssertionError):
            verify(waves, warm, cold)
        warm = replies(True)
        cold[1][3]["tokens"][0] = 7
        with self.assertRaises(AssertionError):
            verify(waves, warm, cold)
        with self.assertRaises(ValueError):
            plan([turns[0], dict(prompt=[1] * 119)], 8, 256, 24)

    def test_release_order_and_hits(self):
        # 8 physical pages. First job uses 4 shared and 2 private,
        # then 4 allocations evict just the two private tail pages.
        pool = RetainedPages(1, 256)
        pool.reserve(1, 0, 128, 33, 0)
        self.assertEqual(pool.available(1, 1), 0)
        pool.release(1)
        self.assertEqual(pool.available(1, 1), 128)
        pool.reserve(2, 0, 96, 1, 0)
        self.assertEqual(pool.available(1, 1), 128)
        pool.release(2)
        pool.reserve(3, 0, 32, 1, 0)
        self.assertEqual(pool.available(1, 1), 64)
        pool.release(3)
        pool.reserve(1, 1, 128, 2, 32)
        self.assertEqual(pool.available(1, 1), 0)
        pool.release(1)
        self.assertEqual(pool.available(1, 2), 128)
        self.assertEqual((pool.retained, pool.used, pool.over), (8, 0, 0))

    def test_live_pressure(self):
        pool = RetainedPages(2, 128)
        pool.reserve(0, 0, 96, 1, 0)
        pool.reserve(1, 0, 96, 1, 0)
        self.assertEqual((pool.slots, pool.peak, pool.over), (5, 8, 1))
        pool.release(1)
        self.assertEqual(pool.available(1, 1), 32)
        pool.release(0)
        self.assertEqual(pool.available(0, 1), 96)
        self.assertEqual(pool.retained, 5)

    def test_pressure_and_scaling(self):
        tasks = [[(0.01, array.array("i", range(n)), 10) for n in (62, 131, 202, 259)]]
        self.assertIs(scaled_prompts(tasks, 1), tasks)
        for factor in (1, 1.25, 1.5):
            sample = scaled_prompts(tasks, factor)
            self.assertEqual([len(p) for _, p, _ in sample[0]], [int(n * factor) for n in (62, 131, 202, 259)])
            baseline = Agents(sample, 4, 8, count=4).run()
            result = Agents(sample, 4, 8, count=4, pressure=True).run()
            self.assertEqual(result["restored"], baseline["restored"])
            self.assertEqual(result["hours"], baseline["hours"])
            self.assertEqual(result["missing_physical_tokens"], 0)
            self.assertEqual(result["missing_physical_turns"], 0)
            self.assertGreaterEqual(result["peak_reserved_tokens"], result["peak_tokens"])
            self.assertEqual(result["overcommitted_turns"], 0)

    def test_kv_budget_and_step_calibration(self):
        tasks = [[(0.01, array.array("i", range(64)), 128)]]
        jobs = dict(tasks=tasks, users=4, slots=4, count=4, pressure=True)
        small = Agents(**jobs, kv_tokens=256).run()
        large = Agents(**jobs, kv_tokens=983040, baseline={b: 1.0 for b in (1, 2, 4)}).run()
        self.assertGreater(small["overcommitted_turns"], 0)
        self.assertEqual(large["overcommitted_turns"], 0)
        self.assertGreater(small["over_requested_s"], 0)
        self.assertLess(large["decode_s"], small["decode_s"])

    def test_finite_slots(self):
        tasks = [[(0.01, array.array("i", range(n)), 10) for n in (62, 131, 202, 259)]]
        full = Agents(tasks, 4, 8, count=4).run()
        self.assertEqual(full["restored"], 4 * (32 + 128 + 192))
        self.assertEqual(full["lost_hits"], 0)
        self.assertEqual(full["output"], 160)
        self.assertEqual(full, Agents(tasks, 4, 8, count=4).run())
        tight = Agents(tasks, 4, 2, count=4).run()
        self.assertGreater(tight["lost_hits"], 0)
        self.assertEqual(tight["output"], full["output"])

    def test_interrupted_decode(self):
        result = interruptions(
            [
                dict(step="decode", active=1, context_min=123, context_max=123, start_ns=0),
                dict(step="prefill", ends=[140], final=[False], end_ns=500000),
                dict(step="prefill", ends=[141], final=[True], end_ns=1500000),
                dict(step="decode", active=2, context_min=124, context_max=141, start_ns=2000000),
                dict(step="prefill", ends=[237], final=[True], end_ns=12500000),
                dict(step="decode", active=1, context_min=237, context_max=237, start_ns=14000000),
            ]
        )
        self.assertEqual(result["interleaved_prefills"], 2)
        self.assertEqual(result["total_gap_ms"], 2)
        self.assertEqual(result["adjacent_ms"]["mean"], 1)
        with self.assertRaises(ValueError):
            interruptions([dict(step="prefill", ends=[140], final=[True], end_ns=0)])

    def test_delays(self):
        batch = [[(0.2, True, False), (0.1, False, True), (0.4, True, True)]]
        single = delays(batch, 1)
        self.assertEqual(single["first_decode_wait_s"]["maximum"], 0)
        self.assertEqual(single["extra_transitions"], 2)
        self.assertAlmostEqual(single["interrupted_s"], 0.5)
        double = delays(batch, 2)
        self.assertEqual(double["first_decode_wait_s"]["maximum"], 0.1)
        self.assertEqual(double["interrupted_s"], 0.4)
        self.assertEqual(double["extra_transitions"], 1)
        self.assertEqual(delays(batch, 4)["first_decode_wait_s"]["maximum"], 0.5)

    def test_wide_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = [
                "suffix " + json.dumps(dict(prefix=p, rows=r, seconds=r / 4096))
                for p in (4096, 32768)
                for r in (128, 512, 2048, 4096)
            ]
            (root / "output.log").write_text("\n".join(data))
            costs = profile(root, 4096)
            self.assertEqual(prefill(2050, 32768, costs), 1)
            tasks = [[(0, array.array("i", range(4096)), 3)]]
            result = Agents(tasks, 1, 1, count=1, chunk=4096, costs=costs).run()
            self.assertEqual(result["prefill_s"], 1)
            self.assertEqual(result["active_decode_s"], {1: result["decode_s"]})
            (root / "output.log").write_text("\n".join(data[:-1]))
            with self.assertRaisesRegex(ValueError, "Missing suffix"):
                profile(root, 4096)
            (root / "output.log").write_text("\n".join(data + data))
            with self.assertRaisesRegex(ValueError, "Invalid suffix"):
                profile(root, 4096)

    def test_intermediate_rows_and_64k_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                "suffix " + json.dumps(dict(prefix=p, rows=n, seconds=n * p / 65536))
                for p in (4096, 32768, 65536)
                for n in (128, 256, 512, 1024, 2048, 4096)
            ]
            (root / "output.log").write_text("\n".join(rows))
            regular = profile(root, 2048)
            extra = profile(root, 2048, include_1024=True)
            self.assertNotIn(1024, regular)
            self.assertNotIn(256, extra)
            narrow = profile(root, 2048, include_1024=True, include_256=True)
            self.assertEqual(prefill(128, 65536, narrow), 128)
            for n in range(129, 257):
                self.assertEqual(prefill(n, 65536, narrow), 256)
            self.assertEqual(prefill(257, 65536, narrow), 512)
            self.assertNotIn(4096, extra)
            self.assertEqual(prefill(513, 65536, regular), 2048)
            self.assertEqual(prefill(512, 65536, extra), 512)
            for n in range(513, 1025):
                self.assertEqual(prefill(n, 65536, extra), 1024)
            self.assertEqual(prefill(1024, 49152, extra), 768)
            self.assertEqual(prefill(1025, 65536, extra), 2048)
            self.assertEqual(prefill(1025, 131072, extra), 2048)

    def test_continuous_admission(self):
        result = gpqa([(128, 11), (128, 6), (128, 6)], 2)
        self.assertEqual(result["underfilled_tail_s"], 0)
        self.assertAlmostEqual(result["hours"] * 3600, 3 * prefill(128) + 5 * (step(2, 130.5) + step(2, 135.5)))
        self.assertEqual(result["peak_tokens"], 138 + 133 + 64)
