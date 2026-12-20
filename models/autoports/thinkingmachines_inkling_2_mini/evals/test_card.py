# SPDX-License-Identifier: Apache-2.0
import json
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import card
from report import read_json
from run import main


class TestCard(unittest.TestCase):
    def test_interval(self):
        self.assertEqual(card.interval([1, 0], True)["percent"], 50.0)
        with self.assertRaises(ValueError):
            card.interval([0.5], True)
        for scores in ([], [-0.1], [float("nan")], [1.01]):
            with self.assertRaises(ValueError):
                card.interval(scores, False)
        nonbinary = card.interval([0.25, 0.75], False)
        self.assertEqual(nonbinary["percent"], 50)
        self.assertEqual(nonbinary["bootstrap_95_percent"], [25.0, 75.0])

    def test_complete(self):
        tasks = [{"id": "a"}]
        reply = dict(
            task_id="a",
            status=200,
            stream=True,
            stream_done=True,
            response_id="id",
            content="no",
            reasoning="yes",
            finish_reason="length",
            usage={"prompt_tokens": 7, "completion_tokens": 9},
            first_token_s=1,
            elapsed_s=2,
        )

        def judge(task, content):
            return content == "yes"

        result = card.grade(tasks, [reply], judge)
        self.assertEqual(result["a"]["score"], 0)
        self.assertEqual(result["a"]["flags"], ["output_cap"])
        for invalid in (
            [],
            [reply, reply],
            [dict(reply, task_id="b")],
            [dict(reply, usage=None)],
            [dict(reply, stream_done=False)],
            [dict(reply, error="timeout")],
        ):
            with self.assertRaises(ValueError):
                card.grade(tasks, invalid, judge)

    def test_served_driver(self):
        self.check_driver("mock_suite", "high", 100, [])

    def test_arc_control(self):
        self.check_driver("arc", "low", 8192, ["--arc-low"])

    def test_direct_arc_control(self):
        self.check_driver("arc", "none", 2048, ["--arc-direct"])

    def check_driver(self, name, effort, limit, extra):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            config = base / "config.json"
            config.write_text("{}")
            counts = base / "counts"
            requests = []

            class Fake(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_GET(self):
                    n = len(requests)
                    counts.write_bytes(struct.pack("<QQQQ", 0, n, 0, 3 * n))
                    self.send_response(200)
                    self.end_headers()
                    for suffix, val in (
                        ("time_to_first_token_seconds_count", n),
                        ("time_to_first_token_seconds_sum", n * 0.05),
                        ("inter_token_latency_seconds_count", n),
                        ("inter_token_latency_seconds_sum", n * 0.02),
                        ("generation_tokens_total", 2 * n),
                    ):
                        self.wfile.write(f"vllm:{suffix} {val}\n".encode())

                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    requests.append(body)
                    counts.write_bytes(struct.pack("<QQQQ", 0, len(requests), 0, 3 * len(requests)))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    resp = dict(
                        id="reply",
                        choices=[{"delta": {"content": "complete"}, "finish_reason": "stop"}],
                        usage={"prompt_tokens": 3, "completion_tokens": 2},
                    )
                    self.wfile.write(("data: " + json.dumps(resp) + "\n\ndata: [DONE]\n\n").encode())

            out = base / "out"
            task = dict(
                id="a", suite="fixture", messages=[{"role": "user", "content": "question"}], expected="complete"
            )
            module = SimpleNamespace(prepare=lambda root: [task], score=lambda task, text: task["expected"] == text)
            with ThreadingHTTPServer(("127.0.0.1", 0), Fake) as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    argv = [
                        "run.py",
                        "run",
                        "card",
                        "fixture",
                        "--model",
                        "local",
                        "--upstream",
                        f"http://127.0.0.1:{server.server_port}/v1",
                        "--dataset-path",
                        temp,
                        "--output",
                        str(out),
                        "--sampling-counts",
                        str(counts),
                        "--server-config",
                        str(config),
                        *extra,
                    ]
                    with (
                        patch.object(sys, "argv", argv),
                        patch.dict(card.SUITES, fixture=(name, 1, 50, 100, 1, True)),
                        patch.dict(sys.modules, {name: module}),
                    ):
                        main()
                finally:
                    server.shutdown()
                    thread.join()
            self.assertEqual(len(requests), 2)
            plan = read_json(out / "plan.json")
            self.assertEqual(plan["sampling"]["reasoning_effort"], effort)
            self.assertEqual(plan["max_new_tokens"], limit)
            self.assertEqual(requests[1]["reasoning_effort"], effort)
            self.assertEqual(requests[1]["max_tokens"], limit)
            if "--arc-direct" in extra:
                self.assertEqual(requests[1]["chat_template_kwargs"], {"enable_thinking": False})
            else:
                self.assertNotIn("chat_template_kwargs", requests[1])
            self.assertEqual(requests[1]["messages"], task["messages"])
            self.assertNotIn("complete", json.dumps(requests))
            summary = read_json(out / "summary.json")
            self.assertEqual(summary["overall"]["correct"], 1)
            self.assertEqual(summary["service"]["sampling"]["decode_steps"], 1)
            self.assertAlmostEqual(summary["service"]["engine_output_tokens_per_s_per_user"], 50)
