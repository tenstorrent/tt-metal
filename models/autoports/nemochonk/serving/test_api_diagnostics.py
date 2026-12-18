# SPDX-License-Identifier: Apache-2.0
"""CPU tests for independent API diagnostics."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .api_diagnostics import NAME, cases, penalties, replay, seed_matrix


class TestDiagnostics(unittest.TestCase):
    def test_controlled(self):
        def reply(body):
            if body["max_tokens"] == 16:
                choice = dict(prompt_token_ids=[1], token_ids=[1, 17, 17, 12, 14, 17])
            else:
                self.assertEqual(body["prompt"], [1, 1, 17, 17])
                self.assertEqual(body["allowed_token_ids"], [12, 14])
                value = body["logit_bias"]["12"]
                value /= body.get("repetition_penalty", 1)
                value -= body.get("frequency_penalty", 0) + body.get("presence_penalty", 0)
                pair = [12, 12 if value > 46.1234 else 14]
                choice = dict(prompt_token_ids=body["prompt"], token_ids=pair)
            return dict(id="synthetic", choices=[choice])

        result = penalties(reply)
        lo, hi = result["bracket"]
        self.assertLess(lo, 6.1234)
        self.assertGreater(hi, 6.1234)
        self.assertLess(hi - lo, 0.06)
        self.assertEqual(len(result["probes"]), 3)
        for name, probe in result["probes"].items():
            self.assertTrue(probe["switched"])
            if name != "repetition_penalty":
                self.assertTrue(probe["restored"])

    def test_full_cap(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "replies").mkdir()
            queries = [
                dict(model=NAME, messages=[], seed=0, max_tokens=50),
                dict(model=NAME, messages=[], seed=1, reasoning_effort="max", max_tokens=2048),
                dict(model=NAME, messages=[], seed=2),
            ]
            files = []
            for idx, payload in enumerate(queries):
                f = d / "replies" / f"{idx}.request"
                f.write_text(json.dumps(payload))
                files.append(dict(file=f.name))
            group = dict(status="failed", group="test_non_uniform_seeding", requests=files)
            (d / "api-evidence.json").write_text(json.dumps(dict(test=group)))
            ((_, _, jobs),) = cases(d, 1024, "high")
            self.assertEqual([p["reasoning_effort"] for _, p in jobs], ["high", "max", "high"])
            self.assertEqual([p.get("max_tokens") for _, p in jobs], [1024, 2048, None])

            def chat(payload):
                self.assertEqual(payload.get("reasoning_effort"), queries[payload["seed"]].get("reasoning_effort"))
                choice = dict(finish_reason="stop", message=dict(content=str(payload["seed"])))
                return dict(id="synthetic", choices=[choice])

            results = replay(d, chat, 1024, "default", d / "replay.json")
            counts = results["test"]["counts"]
            self.assertEqual(counts["visible"], 3)
            self.assertEqual(counts["unique_varied"], 2)
            self.assertEqual(counts["unique_zero"], 1)
            self.assertEqual(json.loads((d / "replies" / "0.request").read_text()), queries[0])

    def test_cancelled_seed_matrix(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "replies").mkdir()
            body = dict(
                model=NAME, messages=[dict(role="user", content="Colors")], seed=8, max_tokens=50, temperature=0.9
            )
            (d / "replies" / "one.request").write_text(json.dumps(body))
            group = dict(status="failed", group="test_non_uniform_seeding", requests=[dict(file="one.request")])
            (d / "api-evidence.json").write_text(json.dumps(dict(original=group)))

            def chat(payload):
                self.assertEqual(payload["temperature"], 0.9)
                self.assertEqual(payload["messages"], body["messages"])
                self.assertEqual(payload["max_tokens"], 1024)
                choice = dict(finish_reason="stop", message=dict(content=str(payload["seed"])))
                return dict(id="synthetic", choices=[choice])

            result = seed_matrix(d, chat, 1024, "default", d / "fresh.json")
            self.assertEqual(result["observed_in_suite"], 1)
            self.assertEqual(len(result["probes"]), 32)
            self.assertEqual(result["counts"]["zero"]["unique"], 1)
            self.assertEqual(result["counts"]["varied"]["unique"], 16)
            self.assertEqual(json.loads((d / "replies" / "one.request").read_text()), body)
            self.assertEqual(json.loads((d / "api-evidence.json").read_text()), dict(original=group))

    def test_pairs(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "replies").mkdir()
            jobs = []
            order = (1, 2, 3, 4, 5, 2, 4, 3, 5, 1)
            for i, seed in enumerate(order):
                body = dict(model=NAME, messages=[], seed=seed, max_tokens=1024)
                if i >= 5:
                    body["presence_penalty"] = 1.2
                path = d / "replies" / f"{i}.request"
                path.write_text(json.dumps(body))
                jobs.append(dict(file=path.name))
            group = dict(status="failed", group="test_penalties", requests=jobs)
            (d / "api-evidence.json").write_text(json.dumps(dict(case=group)))
            seen = set()

            def chat(payload):
                self.assertEqual(payload["max_tokens"], 2048)
                seed = payload["seed"]
                if "presence_penalty" in payload:
                    self.assertIn(seed, seen)
                    seen.remove(seed)
                else:
                    seen.add(seed)
                choice = dict(finish_reason="stop", message=dict(content=str(seed)))
                return dict(id="synthetic", choices=[choice])

            result = replay(d, chat, 2048, "default", d / "pairs.json")
            self.assertEqual(tuple(row["seed"] for row in result["case"]["results"]), order)
            self.assertFalse(seen)
