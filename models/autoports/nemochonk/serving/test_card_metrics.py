# SPDX-License-Identifier: Apache-2.0
"""Verify evaluator accounting and the boundary between probe and timed requests."""

import json
import tempfile
import unittest
from pathlib import Path

from .card_eval import client, parse
from .card_metrics import SAMPLING, analyze


class CheckAccounting(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        d = self.root = Path(self.workspace.name)
        (d / "replies").mkdir()

        def save(name, **values):
            (d / name).write_text(json.dumps(values))

        save("probe.json", id="a")
        save("server.json", model="model")
        save(
            "accounting.json",
            task="atlas",
            start_ns=10,
            end_ns=2_000_000_010,
            host_steps=1,
            decode_steps=10,
            host_first_tokens=0,
            device_first_tokens=1,
            computed_prompt_tokens=48,
            restored_prompt_tokens=16,
        )
        for rid in ("a", "b"):
            save(
                f"replies/{rid}.body",
                id=rid,
                usage=dict(prompt_tokens=64, completion_tokens=11),
                choices=[dict(finish_reason="stop", message=dict(content="A test"))],
            )
        save("replies/b.request", model="model", **SAMPLING)
        save("replies/b.timing", start_ns=11, end_ns=1_000_000_011)
        save("request-metrics.jsonl", id="b", ttft_s=0.2, decode_s=0.8, corrupted=False)

    def test_reproduces_times_and_excludes_probe(self):
        report = analyze(self.root)
        self.assertEqual(report["total_tokens_s"], 5.5)
        self.assertEqual(report["per_user_tokens_s"]["mean"], 12.5)
        self.assertEqual(report["host_fraction"], 0.1)
        self.assertEqual(report["requests"], 1)
        self.assertEqual(report["ttft_s"]["mean"], 0.2)

    def test_terminal_inventory_is_explicit(self):
        args = ["terminal", "--assets", str(self.root), "--dataset", str(self.root)]
        base = "http://127.0.0.1:8187"
        self.assertNotIn("--rebuilt-images", client(parse(args), base))
        inventory = str((self.root / "inventory.json").resolve())
        Path(inventory).write_text("{}")
        extra = ["--rebuilt-images", inventory]
        cmd = client(parse(args + extra), base)
        i = cmd.index("--rebuilt-images")
        self.assertEqual(cmd[i : i + 2], extra)

    def test_interleaved_streamed_tool_fragments(self):
        p = self.root / "replies/b.request"
        p.write_text(json.dumps(dict(json.loads(p.read_text()), stream=True, tools=[{"type": "function"}])))
        data = json.loads(p.with_suffix(".body").read_text())
        events = []
        for index, value in ((0, '{"arg":'), (1, "{}"), (0, "[1]}")):
            fn = dict(arguments=value)
            if value != "[1]}":
                fn["name"] = "do_work"
            delta = dict(tool_calls=[dict(index=index, function=fn)])
            events.append(dict(id=data["id"], choices=[dict(delta=delta)]))
        events.append(dict(id=data["id"], choices=[dict(finish_reason="tool_calls", delta={})], usage=data["usage"]))
        p.with_suffix(".body").write_text(
            "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n"
        )
        self.assertFalse(analyze(self.root)["review"])

    def test_missing_metrics(self):
        (self.root / "request-metrics.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Missing response timing"):
            analyze(self.root)

    def test_implicit_effort(self):
        p = self.root / "replies/b.request"
        data = json.loads(p.read_text())
        del data["reasoning_effort"]
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "model or sampling"):
            analyze(self.root)
