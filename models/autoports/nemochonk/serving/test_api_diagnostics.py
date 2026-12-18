# SPDX-License-Identifier: Apache-2.0
"""CPU tests for independent API diagnostics."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .api_diagnostics import NAME, cases, penalties, replay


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
