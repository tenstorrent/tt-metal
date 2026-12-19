# SPDX-License-Identifier: Apache-2.0
"""CPU-only validation using pinned fixtures and an in-memory SSE response."""

import argparse
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import omniscience as omni

DATA = Path(os.environ.get("NEMO_OMNISCIENCE_DATA", Path(__file__).resolve().parent / "_local/omniscience"))


class TestPublicOmniscience(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        omni.prepare(DATA)

    def test_all_tasks_and_blind_grading(self):
        cases = omni.selection(DATA)
        known_prompts = {case["prompt"] for case in cases}
        self.assertEqual(len(known_prompts), 300)

        def respond(req, timeout):
            body = json.loads(req.data)
            self.assertEqual(body["model"], omni.MODEL)
            self.assertEqual(body["max_tokens"], omni.DEFAULT_CAP)
            self.assertTrue(body["stream"])
            self.assertEqual(body["stream_options"], {"include_usage": True})
            self.assertEqual(len(body["messages"]), 1)
            self.assertEqual(body["messages"][0]["role"], "user")
            self.assertIn(body["messages"][0]["content"], known_prompts)
            self.assertNotIn("tools", body)
            self.assertEqual({k: body[k] for k in omni.common.SAMPLING}, omni.common.SAMPLING)
            chunks = [
                {"id": "abc", "choices": [{"delta": {"reasoning_content": "HIDDEN_SYNTHETIC"}}]},
                {"choices": [{"delta": {"content": "Synthetic final answer."}, "finish_reason": "stop"}]},
                {"usage": {"prompt_tokens": 10, "completion_tokens": 4}, "choices": []},
            ]
            stream = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
            return io.BytesIO((stream + "data: [DONE]\n\n").encode())

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "synthetic"
            args = argparse.Namespace(
                out=out,
                data_dir=DATA,
                workers=16,
                timeout=120,
                api_base="http://test/v1",
                model=omni.MODEL,
                max_tokens=omni.DEFAULT_CAP,
                server_config=None,
                dry_run=False,
            )
            with (
                patch("urllib.request.urlopen", side_effect=respond),
                patch.object(omni.common, "collect_metrics", return_value={}),
            ):
                self.assertEqual(omni.run(args), 0)
            self.assertEqual(len(list(out.glob("*.sse"))), 300)
            packets = omni.read_jsonl(out / "judge.jsonl")
            self.assertEqual(len(packets), 300)
            for packet in packets:
                self.assertEqual(set(packet), {"key", "prompt"})
                self.assertEqual(packet["key"], omni.sha(packet["prompt"].encode()))
                self.assertNotIn("HIDDEN_SYNTHETIC", packet["prompt"])
                self.assertNotIn(omni.MODEL, packet["prompt"])
                self.assertIn("Predicted answer: Synthetic final answer.", packet["prompt"])
            grades = [dict(key=row["key"], grade="ABCD"[j % 4]) for j, row in enumerate(packets)]
            path = out / "synthetic_grades.jsonl"
            omni.write_jsonl(path, grades)
            score_args = argparse.Namespace(
                out=out, data_dir=DATA, grades=path, judge_model="synthetic", judge_effort="none"
            )
            self.assertEqual(omni.score(score_args), 0)
            report = json.loads((out / "summary.json").read_text())
            self.assertEqual(report["overall"]["n"], 300)
            self.assertEqual(report["overall"]["accuracy"]["pct"], 25)
            self.assertAlmostEqual(report["overall"]["non_hallucination"]["pct"], 200 / 3)
            self.assertEqual(report["overall"]["index"]["points"], 0)
            self.assertEqual(report["generation"]["output_tokens"], 1200)
            self.assertEqual(sorted(d["n"] for d in report["by_domain"].values()), [45, 45, 45, 45, 60, 60])
            for invalid in (
                grades[:-1],
                grades + [grades[0]],
                [dict(key="stale", grade="A")] + grades[1:],
                [dict(key=grades[0]["key"], grade="CORRECT")] + grades[1:],
            ):
                path.write_text("".join(json.dumps(r) + "\n" for r in invalid))
                with self.assertRaises(ValueError):
                    omni.score(score_args)

    def test_reject_changed_input_and_missing_response(self):
        for name in omni.FILES:
            with self.assertRaises(ValueError):
                omni.verify(name, b"modified")
        cases = omni.selection(DATA)
        with self.assertRaises(ValueError):
            omni.blind_packets(cases, [], "{question}")
        bad = dict(id=cases[0]["id"], content="", finish_reason=None, error="timeout")
        with self.assertRaises(ValueError):
            omni.blind_packets(cases[:1], [bad], "{question}")

    def test_metric_boundaries(self):
        self.assertIsNone(omni.metrics(["A"])["non_hallucination"]["pct"])
        self.assertEqual(omni.metrics(["B"])["index"]["points"], -100)
        self.assertEqual(omni.metrics(["D"])["non_hallucination"]["pct"], 100)


if __name__ == "__main__":
    unittest.main()
