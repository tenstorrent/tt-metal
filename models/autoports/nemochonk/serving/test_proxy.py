# SPDX-License-Identifier: Apache-2.0
"""CPU-only HTTP projection controls on deterministic synthetic timing logs."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .proxy import backtest, measure, project


class ProxyTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.r = dict(
            users=2,
            capacity=16,
            kv_tokens=526336,
            context=32896,
            length=128,
            outputs=4,
            repeats=1,
            prefill_steps=1,
            decode_steps=3,
            stats_offset=2,
            preemptions=0,
            recomputed_prompt_tokens=0,
            host_steps=0,
            host_first_tokens=0,
            mean_ttft_s=0.1,
            mean_step_ms=12,
            wall_s=0.138,
            aggregate_wall_tokens_per_s=8 / 0.138,
        )
        self.replies = [
            dict(
                start_s=0,
                first_s=0.1,
                last_s=0.136,
                end_s=0.138,
                usage=dict(prompt_tokens=128, completion_tokens=4, prompt_tokens_details=dict(cached_tokens=0)),
                events=[[1, 0.1], [2, 0.112], [4, 0.136]],
            )
            for _ in range(2)
        ]
        self.steps = [
            dict(
                step="prefill",
                start_ns=0,
                end_ns=90000000,
                starts=[0, 0],
                ends=[128, 128],
                final=[True, True],
                device_first_tokens=2,
            )
        ]
        self.steps += [
            dict(
                step="decode",
                start_ns=100000000 + i * 11000000,
                end_ns=101000000 + i * 11000000,
                active=2,
                bucket=2,
                host=False,
                context_min=128 + i,
                context_max=128 + i,
            )
            for i in range(3)
        ]
        self.before = (1, 0.085, 3, 0.030)
        self.after = (3, 0.275, 9, 0.102)

    def sample(self):
        root = self.folder
        (root / "sweep.jsonl").write_text(json.dumps(self.r))
        (root / "steps.jsonl").write_text("x\n" + "\n".join(map(json.dumps, self.steps)) + "\ntrailing wave")
        (root / "b2-p128-o4-r0.json").write_text(json.dumps(self.replies))
        for key, values in (("before", self.before), ("after", self.after)):
            names = (
                "time_to_first_token_seconds_count",
                "time_to_first_token_seconds_sum",
                "inter_token_latency_seconds_count",
                "inter_token_latency_seconds_sum",
            )
            (root / f"b2-p128-o4.{key}.txt").write_text(
                "\n".join(f"vllm:{n}{{}} {v}" for n, v in zip(names, values, strict=True))
            )
        return measure(root, 2, 128, 4)

    def test_projection(self):
        result = self.sample()
        self.assertAlmostEqual(result["prometheus"]["ttft_ms"], 95)
        self.assertAlmostEqual(result["client_tail_ms"], 2)
        self.assertAlmostEqual(result["client_minus_adapter_ms"]["step"], 1)
        same = project(result)
        for key in ("ttft_ms", "step_ms", "wall_ms", "wall_tokens_s"):
            self.assertAlmostEqual(same[key], result["means"][key])
        faster = project(result, prefill_ms=80, submission_ms=9)
        self.assertAlmostEqual(faster["wall_ms"], 122)
        self.assertAlmostEqual(faster["wall_tokens_s"], 8000 / 122)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                project(result, submission_ms=bad)
        target = self.sample()
        target["means"]["prefill_ms"] -= 5
        delta = backtest(result, target)["error_ms"]
        self.assertAlmostEqual(delta["ttft_ms"], -5)
        self.assertAlmostEqual(delta["wall_ms"], -5)
        target["geometry"]["users"] = 1
        with self.assertRaises(ValueError):
            backtest(result, target)

    def test_invalid_inputs(self):
        for record, key, bad in (
            (self.r, "prefill_steps", 2),
            (self.r, "preemptions", 1),
            (self.r, "recomputed_prompt_tokens", 1),
            (self.r, "mean_step_ms", 11),
            (self.steps[0], "starts", [32, 0]),
            (self.steps[0], "device_first_tokens", 1),
            (self.steps[1], "host", True),
            (self.steps[2], "active", 1),
            (self.steps[3], "context_min", 128),
            (self.replies[0], "events", [[2, 0.112], [4, 0.136]]),
        ):
            with self.subTest(key=key):
                current = record[key]
                record[key] = bad
                with self.assertRaises(ValueError):
                    self.sample()
                record[key] = current
        self.after = (3, 0.275, 10, 0.102)
        with self.assertRaises(ValueError):
            self.sample()
