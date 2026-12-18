# SPDX-License-Identifier: Apache-2.0
"""Read-only serving progress on incomplete and completed captures."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .progress import NS, progress, recent, records


def write(path, *rows, partial=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + ('{"unfinished":' if partial else ""))


class TestProgress(unittest.TestCase):
    def test_tail(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "tail.jsonl"
            self.assertEqual(list(records(p)), [])
            write(p, *[dict(n=i, text="x" * (110000 if i == 123 else 600)) for i in range(300)], partial=True)
            for count in [1, 15, 175, 176, 177, 180, 250, 300, 1000]:
                self.assertEqual([r["n"] for r in records(p, count)], list(range(max(0, 300 - count), 300)))
            self.assertEqual(len(list(records(p))), 300)

    def test_gpqa(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "gpqa198"
            replies = root / "replies"
            self.assertIn("waiting", progress(root)["status"])
            write(folder / "manifest.json", dict(task_ids=["a", "b"], max_tokens=65536))
            write(root / "server.json", dict(flags=["--context", "73728"]))
            write(root / "probe.json", dict(files=["/abs/path/1-probe.body"], id="probe"))
            write(
                folder / "tasks.jsonl",
                dict(id="a", usage=dict(prompt_tokens=120, completion_tokens=40), finish_reason="stop", ttft_s=0.8),
                partial=True,
            )
            write(
                root / "request-metrics.jsonl",
                dict(id="probe"),
                dict(id="x", ttft_s=0.5, corrupted=False, preemptions=2),
                partial=True,
            )
            write(
                root / "steps.jsonl",
                dict(step="decode", start_ns=1, end_ns=3, bucket=1, host=True),
                dict(
                    step="prefill",
                    start_ns=NS,
                    end_ns=2 * NS,
                    starts=[0, 1024],
                    ends=[128, 1536],
                    final=[False, True],
                    device_first_tokens=1,
                    saved=2,
                    reused=1024,
                ),
                dict(step="decode", start_ns=2 * NS, end_ns=3 * NS, bucket=4, active=3, host=False),
                partial=True,
            )
            write(replies / "1-probe.body", partial=True)
            write(replies / f"{NS}-eval.body", partial=True)
            now = 200 * NS
            d = progress(root, now_ns=now)
            self.assertEqual(d["clients"]["tasks_logged"], 1)
            self.assertEqual(d["clients"]["stream_ttft_s"]["mean"], 0.8)
            self.assertEqual(d["clients"]["remaining_at_longest"], 73728 - 120)
            self.assertIsNone(d["clients"]["cached"])
            self.assertEqual(d["server"]["preemptions"], 2)
            self.assertEqual(d["open_replies"], 1)
            self.assertEqual(d["last_step_age_s"], 197)
            self.assertEqual(d["warnings"], ["open request with no recent adapter return"])
            self.assertEqual(progress(root, now_ns=now, stale=201)["warnings"], [])
            self.assertEqual(d["recent"]["computed_prompt"], 640)
            self.assertEqual(d["recent"]["restored_prompt"], 1024)
            self.assertEqual(d["recent"]["host_first_tokens"], 0)
            self.assertEqual(d["recent"]["decode_rows_s"], 1.5)
            self.assertEqual(d["recent"]["decode_buckets"], {4: 1})
            write(replies / f"{NS}-eval.timing", dict(start_ns=NS, end_ns=now))
            self.assertEqual(progress(root, now_ns=now)["warnings"], [])
            write(root / "accounting.json", dict(start_ns=NS))
            self.assertEqual(progress(root)["status"], "accounting written")
            self.assertEqual(progress(root, steps=1)["recent"]["steps"], 1)
            with self.assertRaises(ValueError):
                progress(root, stale=0)
            with self.assertRaises(ValueError):
                progress(root, steps=0)

    def test_swe(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "swe100"
            write(
                folder / "manifest.json",
                dict(tasks=["a", "b"], agent_config=dict(model=dict(model_kwargs=dict(max_tokens=16384)))),
            )
            write(folder / "agent/preds.json", dict(a={}))
            usage = dict(prompt_tokens=640, completion_tokens=15, prompt_tokens_details=dict(cached_tokens=384))
            write(
                folder / "model_replies.jsonl",
                dict(response=dict(usage=usage, choices=[dict(finish_reason="tool_calls")])),
                partial=True,
            )
            write(root / "request-metrics.jsonl", dict(id="b", corrupted=True, preemptions=0, ttft_s=0.4))
            d = progress(root)
            self.assertEqual(d["clients"]["tasks_logged"], 1)
            self.assertEqual(d["clients"]["hit_fraction"], 0.6)
            self.assertEqual(d["clients"]["max_tokens"], 16384)
            self.assertEqual(d["clients"]["finishes"], {"tool_calls": 1})
            self.assertEqual(d["warnings"], ["corrupted request metric"])
            self.assertIsNone(d["recent"]["decode_rows_s"])
            write(folder / "agent/preds.json", partial=True)
            self.assertFalse(progress(root)["clients"]["tasks_logged"])
            old = recent([dict(step="decode", start_ns=0, end_ns=10, bucket=8, host=False)])
            self.assertIsNone(old["decode_rows"])
