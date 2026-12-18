# SPDX-License-Identifier: Apache-2.0
"""Reply capture correlation, including capped turns dropped by agent trajectories."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .scan import flags_for, scan


def save(path, data):
    path.write_text(json.dumps(data) + "\n")


def turn(rid, finish="tool_calls", command="pwd", text=None):
    message = dict(role="assistant", content=text)
    if command:
        message["tool_calls"] = [
            dict(
                id="Call00001", type="function", function=dict(name="bash", arguments=json.dumps(dict(command=command)))
            )
        ]
    return dict(
        id=rid,
        usage=dict(prompt_tokens=340, completion_tokens=16384 if finish == "length" else 52),
        choices=[dict(message=message, finish_reason=finish)],
    )


class TestScan(unittest.TestCase):
    def test_thresholds(self):
        phrase = " ".join(f"w{i}" for i in range(24)) + " "
        self.assertEqual(flags_for(phrase * 2), set())
        self.assertEqual(flags_for(phrase * 3), {"repeated_passage"})
        self.assertEqual(flags_for(phrase * 2 + " ".join(map(str, range(512))) + " " + phrase), set())
        self.assertIn("invalid_characters", flags_for("broken \ufffd"))
        self.assertIn("literal_control_marker", flags_for("stray [TOOL_CALLS]"))
        self.assertIn("non_latin_text", flags_for("文本" * 13))

    def test_agent_dropped_turn(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "swe-easy"
            task = "example__project-12"
            replies = root / "replies"
            agent = folder / "agent" / task
            agent.mkdir(parents=True)
            replies.mkdir()
            (folder / "agent_dataset").mkdir()
            save(folder / "manifest.json", {})
            problem = "Find the current working directory."
            save(folder / "agent_dataset/test.json", [dict(instance_id=task, problem_statement=problem)])
            rows = [turn("one"), turn("two", "length", None, "long answer"), turn("three", command="git fetch origin")]
            for i, row in enumerate(rows):
                save(replies / f"{i}.body", row)
                save(replies / f"{i}.request", dict(messages=[dict(role="user", content="Problem\n" + problem)]))
            save(agent / f"{task}.traj.json", dict(messages=[dict(extra=dict(response=rows[i])) for i in (0, 2)]))
            (folder / "model_replies.jsonl").write_text("".join(json.dumps(dict(response=r)) + "\n" for r in rows))
            report = scan(root)
            ok, capped, review = report["rows"]
            self.assertEqual(report["missing_captures"], [])
            self.assertEqual(ok["flags"], [])
            self.assertEqual(capped["task"], task)
            self.assertEqual(capped["flags"], ["absent_from_trajectory", "output_cap"])
            self.assertEqual(review["flags"], ["possible_retrieval"])
            self.assertEqual(review["review_tool_indices"], [0])

    def test_context_limit(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "gpqa10"
            folder.mkdir()
            save(folder / "manifest.json", {})
            save(root / "server.json", dict(flags=["--users", "1", "--context", "128"]))
            replies = root / "replies"
            replies.mkdir()
            usage = dict(prompt_tokens=100, completion_tokens=28)
            save(folder / "tasks.jsonl", dict(id="task", prompt="question", id_response="chat", usage=usage))
            for requested, finish, expected in (
                (dict(max_tokens=128), "length", {"output_cap": 1, "context_limited": 1}),
                (dict(max_completion_tokens=128), "length", {"output_cap": 1, "context_limited": 1}),
                (dict(max_completion_tokens=28, max_tokens=128), "length", {"output_cap": 1}),
                (dict(max_tokens=28), "length", {"output_cap": 1}),
                ({}, "length", {"output_cap": 1}),
                (dict(max_tokens=128), "stop", {}),
            ):
                with self.subTest(requested=requested, finish=finish):
                    save(replies / "a.request", requested)
                    event = dict(id="chat", choices=[dict(finish_reason=finish, delta=dict(content="A"))], usage=usage)
                    (replies / "a.body").write_text("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")
                    self.assertEqual(scan(root)["flag_counts"], expected)

    def test_stream(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            f = root / "gpqa10"
            f.mkdir()
            replies = root / "replies"
            replies.mkdir()
            save(root / "probe.json", dict(files=["probe.body"]))
            save(replies / "probe.body", {})
            save(f / "manifest.json", {})
            usage = dict(prompt_tokens=10, completion_tokens=34)
            save(f / "tasks.jsonl", dict(id="task", prompt="question", id_response="chat", usage=usage))
            data = dict(id="chat", choices=[dict(finish_reason="stop", delta=dict(content="Answer A"))], usage=usage)
            response = "data: " + json.dumps(data) + "\n\n"
            save(replies / "a.request", dict(messages=[]))
            p = replies / "a.body"
            p.write_text(response + "data: [DONE]\n\n")
            self.assertEqual(scan(root)["flag_counts"], {})
            p.write_text(response)
            self.assertEqual(scan(root)["flag_counts"], dict(incomplete_stream=1))
            p.write_text("{")
            self.assertEqual(scan(root)["missing_captures"], ["chat"])
