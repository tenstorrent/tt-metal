# SPDX-License-Identifier: Apache-2.0
"""CPU-only evidence joins, first-token metrics and conservative legacy estimates."""

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .analyze import NS
from .review import review
from .test_scan import save, turn
from .trajectory import install_token_log


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def job(root):
    folder = root / "swe-short"
    (folder / "agent_dataset").mkdir(parents=True)
    save(folder / "manifest.json", {})
    save(
        folder / "agent_dataset/test.json", [dict(instance_id=t, problem_statement=t) for t in ("one", "two", "three")]
    )
    replies = root / "replies"
    replies.mkdir()
    clients = []
    messages = {"one": [], "two": []}
    for i, task in enumerate(["one", "two", "one", "one", "one"]):
        rid = f"turn{i}"
        reply = turn(rid, command="git fetch origin" if i == 1 else "pwd")
        if i == 4:
            reply = turn(rid, "length", None, "cut at cap")
        else:
            messages[task].extend(
                [
                    dict(role="assistant", extra=dict(response=reply)),
                    dict(role="tool", tool_call_id="Call00001", extra=dict(returncode=i, raw_output="test output")),
                ]
            )
        clients.append(dict(response=reply))
        save(replies / f"{i}.body", reply)
        save(replies / f"{i}.request", dict(messages=[dict(role="user", content=task)]))
        start = max(i - 1, 0) * 5
        save(replies / f"{i}.timing", dict(start_ns=start * NS, end_ns=(start + 4) * NS))
    for task, msgs in messages.items():
        agent = folder / "agent" / task
        agent.mkdir(parents=True)
        save(agent / (task + ".traj.json"), dict(messages=msgs, info=dict(exit_status="Submitted", submission="patch")))
    write_lines(folder / "model_replies.jsonl", clients)
    save(
        folder / "summary.json",
        dict(rows=[dict(id="one", correct=True, audited_correct=False)], awaiting_audit=["two"]),
    )


class TestReview(unittest.TestCase):
    def test_vllm_timing_observer(self):
        class Handler:
            async def chat_completion_full_generator(self, request, result_generator, request_id):
                return [x async for x in result_generator]

        with TemporaryDirectory() as d:
            root = Path(d)
            job(root)
            path = root / "request-metrics.jsonl"
            install_token_log(Handler, timings=path)
            metrics = SimpleNamespace(
                first_token_latency=1.3,
                queued_ts=3,
                scheduled_ts=3.4,
                first_token_ts=4.2,
                last_token_ts=6.2,
                num_preemptions=1,
                is_corrupted=False,
            )
            result = SimpleNamespace(finished=True, metrics=metrics)

            async def stream():
                yield result

            actual = asyncio.run(Handler().chat_completion_full_generator(None, stream(), "turn0"))
            self.assertEqual(actual, [result])
            self.assertFalse((root / "token-ids.jsonl").exists())
            report = review(root)
            self.assertEqual(report["awaiting_audit"], ["two"])
            self.assertEqual(report["scan"]["missing_tasks"], ["three"])
            self.assertEqual(report["aggregate"]["timing_sources"], {"vllm": 1, "unknown": 4})
            one = report["tasks"]["one"]
            self.assertTrue(one["raw"])
            self.assertFalse(one["audited"])
            self.assertEqual(one["turns"], 4)
            self.assertEqual(one["flags"]["preempted"], 1)
            self.assertEqual(one["flags"]["repeated_tool_turn"], 1)
            self.assertEqual(one["flags"]["output_cap"], 1)
            self.assertEqual(one["between_calls_s"], 3)
            self.assertEqual(one["vllm"]["ttft_s"]["mean"], 1.3)
            self.assertEqual(one["vllm"]["weighted_decode_tps"], 25.5)
            self.assertEqual(report["tasks"]["three"]["turns"], 0)
            self.assertNotIn("replies", one)
            task = review(root, task="two", turn=1, chars=0)["two"]
            self.assertEqual(task["patch"], "patch")
            tool = task["replies"][0]["tools"][0]
            self.assertTrue(tool["review"])
            self.assertEqual(tool["result"]["returncode"], 1)
            capped = review(root, task="one", turn=4)["one"]["replies"][0]
            self.assertIn("absent_from_trajectory", capped["flags"])
            self.assertEqual(capped["answer"], "cut at cap")

    def test_full_audit(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            job(root)
            report = review(root, details=True, chars=0)
            self.assertEqual(report["scan"]["missing_tasks"], ["three"])
            for name in ("one", "two", "three"):
                self.assertEqual(report["tasks"][name], review(root, task=name, chars=0)[name])
            with self.assertRaises(ValueError):
                review(root, task="two", details=True)

    def test_avoid_ambiguous_estimates(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            job(root)
            steps = []
            for start in (0, 5):
                steps.extend(
                    [
                        dict(step="prefill", start_ns=start * NS, ends=[340], final=[True]),
                        dict(
                            step="decode",
                            start_ns=(start + 2) * NS,
                            active=1,
                            reload=True,
                            context_min=340,
                            context_max=340,
                        ),
                    ]
                )
            write_lines(root / "steps.jsonl", steps)
            report = review(root)
            self.assertEqual(report["aggregate"]["timing_sources"], {"estimated_http": 1, "unknown": 4})
            self.assertEqual(report["aggregate"]["estimated_http"]["ttft_s"]["mean"], 2)
            self.assertEqual(report["tasks"]["two"]["timing_sources"], {"unknown": 1})
            with self.assertRaises(ValueError):
                review(root, task="one", turn=6)
