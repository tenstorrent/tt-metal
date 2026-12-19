# SPDX-License-Identifier: Apache-2.0

import csv
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from reply_log import Reply, pin_request
from report import audit_candidates, generate, iter_rows, read_json, read_rows, score, write_json
from run import HERE, gpqa_question, group_concurrency, harbor_groups, swe_checkpoint


class CaptureIDs(unittest.TestCase):
    def test_engine_timing(self):
        from report import server_accounting

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for edge, n in (("before", 7), ("after", 9)):
                (root / f"metrics-{edge}.txt").write_text(
                    f'vllm:time_to_first_token_seconds_count{{engine="0"}} {n}\n'
                    f'vllm:time_to_first_token_seconds_sum{{engine="0"}} {n * 3}\n'
                    f'vllm:inter_token_latency_seconds_count{{engine="0"}} {n * 20}\n'
                    f'vllm:inter_token_latency_seconds_sum{{engine="0"}} {n / 2}\n'
                )
            rows = [
                dict(usage=dict(prompt_tokens=30, completion_tokens=count), first_token_s=None) for count in (5, 37)
            ]
            stats = server_accounting(root, rows, 11)
            self.assertTrue(stats["engine_timing_matches_usage"])
            self.assertEqual(stats["engine_mean_ttft_s"], 3)
            self.assertEqual(stats["engine_output_tokens_per_s_per_user"], 40)
            self.assertIsNone(stats["streaming_mean_ttft_s"])
            rows[0]["usage"]["completion_tokens"] += 1
            incomplete = server_accounting(root, rows, 11)
            self.assertFalse(incomplete["engine_timing_matches_usage"])
            self.assertIsNone(incomplete["engine_mean_ttft_s"])
            self.assertIsNone(incomplete["engine_output_tokens_per_s_per_user"])

    def test_interrupted_stream(self):
        from report import server_accounting

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counters = {
                "time_to_first_token_seconds_count": 2,
                "time_to_first_token_seconds_sum": 3.25,
                "inter_token_latency_seconds_count": 40,
                "inter_token_latency_seconds_sum": 1.25,
                "generation_tokens_total": 42,
            }
            rows = [
                dict(usage=dict(prompt_tokens=30, completion_tokens=5), first_token_s=None),
                dict(usage=None, first_token_s=2.0),
            ]
            for expected in (True, False):
                for edge, n in (("before", 1), ("after", 2)):
                    (root / f"metrics-{edge}.txt").write_text(
                        "".join(f"vllm:{key} {value * n}\n" for key, value in counters.items())
                    )
                stats = server_accounting(root, rows, 10)
                self.assertFalse(stats["engine_timing_matches_usage"])
                self.assertIsNone(stats["engine_mean_ttft_s"])
                self.assertIsNone(stats["engine_output_tokens_per_s_per_user"])
                self.assertEqual(stats["completion_tokens"], 5)
                engine = stats["engine_counters"]
                self.assertEqual(engine["consistent"], expected)
                self.assertEqual(engine["tokens_without_proxy_usage"], 37 if expected else None)
                self.assertEqual(engine["output_tokens_per_wall_s"], 4.2 if expected else None)
                counters["generation_tokens_total"] += 1

    def test_step_accounting(self):
        from report import worker_counts

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertIsNone(worker_counts(root))
            for edge, n in (("before", 1), ("after", 2)):
                write_json(
                    root / f"sampling-{edge}.json", dict(host=2 * n, full=3 * n, filtered=5 * n, prefill_tokens=n * 860)
                )
            counts = worker_counts(root)
            self.assertEqual(counts["decode_steps"], 10)
            self.assertEqual(counts["host_step_fraction"], 0.2)
            self.assertEqual(counts["prefill_tokens"], 860)
            write_json(root / "sampling-after.json", dict(host=0, full=6, filtered=10, prefill_tokens=1720))
            with self.assertRaises(ValueError):
                worker_counts(root)

    def test_reply(self):
        old = Reply().as_dict()
        self.assertNotIn("token_ids", old)
        self.assertNotIn("prompt_token_ids", old)
        with patch.dict("os.environ", {"INKLING_CAPTURE_IDS": "1"}):
            payload = {"stream": True}
            pin_request(payload, "mock", {}, 8)
            self.assertTrue(payload["return_token_ids"])
        streamed, full = Reply(), Reply()
        streamed.accept({"prompt_token_ids": [4, 5], "choices": [{"delta": {"role": "assistant"}}]}, 0.1)
        for token in (6, 7):
            streamed.accept({"choices": [{"token_ids": [token]}]}, 0.2)
        streamed.accept({"usage": {"completion_tokens": 2}}, 0.3)
        full.accept({"prompt_token_ids": [4, 5], "choices": [{"token_ids": [6, 7]}]}, 0.2)
        for reply in (streamed, full):
            self.assertEqual(reply.as_dict()["prompt_token_ids"], [4, 5])
            self.assertEqual(reply.as_dict()["token_ids"], [6, 7])
        with self.assertRaises(ValueError):
            streamed.accept({"prompt_token_ids": [4]}, 0.4)


class MockChat(BaseHTTPRequestHandler):
    def log_message(self, _format, *args):
        pass

    def do_GET(self):
        body = b'vllm:num_preemptions_total{engine="0"} 0\n'
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(payload)
        result_id = f"request-{len(self.server.calls)}"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.chunk({"id": result_id, "choices": [{"delta": {"reasoning": "Reasoning fragment."}}]})
        time.sleep(0.025)
        prompt = payload["messages"][-1]["content"]
        letter = prompt.split("\n\n")[1].split()[-1] if "\n\n" in prompt else "A"
        self.chunk(
            {"id": result_id, "choices": [{"delta": {"content": f"Final answer: {letter}"}, "finish_reason": "stop"}]}
        )
        self.chunk(
            {
                "id": result_id,
                "choices": [],
                "usage": {"prompt_tokens": 23, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": 2}},
            }
        )
        self.wfile.write(b"data: [DONE]\n\n")

    def chunk(self, body):
        self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
        self.wfile.flush()


def write_gpqa_fixture(path):
    manifest = read_json(HERE / "tasks.json")["gpqa"]["gpqa10"]
    known = {task["row"]: task["record_id"] for task in manifest}
    rows = []
    for i in range(198):
        row = {
            "Record ID": known.get(i, f"fake-{i}"),
            "Question": "placeholder",
            "Correct Answer": "one",
            "Incorrect Answer 1": "two",
            "Incorrect Answer 2": "three",
            "Incorrect Answer 3": "four",
            "Question Difficulty_EV_1": "Hard graduate level",
            "Question Difficulty_EV_2": "Hard graduate level",
        }
        row["Question"] = f"An offline fixture {gpqa_question(row)['expected']}"
        rows.append(row)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class OfflineTest(unittest.TestCase):
    def test_swe100_wall_budget(self):
        self.assertEqual(group_concurrency({"concurrency": 4}, 1800), 4)
        plan = {"concurrency": 4, "swe10_workers": 2, "swe10_time_margin": 1.2, "estimate": {"budget_hours": 22}}
        self.assertEqual(group_concurrency(plan), 2)
        self.assertEqual(group_concurrency(plan, 6600), 2)
        self.assertEqual(group_concurrency(plan, 6601), 4)

    def test_swe100_checkpoint(self):
        swe = read_json(HERE / "tasks.json")["swe"]
        first, rest = harbor_groups("swe100", swe["swe100"])
        self.assertEqual([len(first), len(rest)], [10, 90])
        self.assertEqual(first + rest, swe["swe100"])
        self.assertEqual(harbor_groups("swe10", first), [first])
        self.assertEqual(harbor_groups("swe-short", swe["short"]), [[t] for t in swe["short"]])
        with self.assertRaises(ValueError):
            harbor_groups("swe100", first * 10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = root / "harbor" / "swe100-01" / "trial"
            trial.mkdir(parents=True)
            write_json(trial / "result.json", {"task_name": first[0]["id"], "trial_name": "trial"})
            swe_checkpoint(root, first, 3600)
            actual = read_json(root / "swe10-checkpoint.json")
            self.assertEqual(actual["raw"]["overall"], score(0, 10))
            self.assertEqual(actual["missing"], [t["id"] for t in first[1:]])
            self.assertEqual(actual["unscored"], [first[0]["id"]])
            self.assertEqual(actual["elapsed_hours"], 1)
            self.assertFalse((root / "summary.json").exists())

    def test_incremental_replies(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "replies.jsonl"
            self.assertEqual(read_rows(path), [])
            first = {"content": "a\u2028b", "prompt_token_ids": [1, 2]}
            path.write_text(json.dumps(first, ensure_ascii=False) + "\n{", encoding="utf-8")
            replies = iter_rows(path)
            self.assertEqual(next(replies), first)
            with self.assertRaises(json.JSONDecodeError):
                next(replies)

    def test_gpqa_stream_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", 0), MockChat) as server:
            root = Path(temp)
            csv_path = root / "fixture.csv"
            write_gpqa_fixture(csv_path)
            output = root / "gpqa10"
            server.calls = []
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(HERE / "run.py"),
                        "run",
                        "gpqa10",
                        "--dataset-path",
                        str(csv_path),
                        "--output",
                        str(output),
                        "--upstream",
                        f"http://127.0.0.1:{server.server_port}/v1",
                        "--parallel",
                        "4",
                        "--max-new-tokens",
                        "24",
                    ],
                    check=True,
                    timeout=20,
                )
            finally:
                server.shutdown()
                thread.join()
            summary = read_json(output / "summary.json")
            self.assertEqual(summary["raw"]["overall"]["correct"], 10)
            self.assertEqual(summary["service"]["preemptions"], 0)
            self.assertEqual(summary["service"]["cached_prompt_tokens"], 20)
            self.assertEqual(summary["service"]["requests_with_usage"], 10)
            self.assertFalse(summary["reply_scan"])
            self.assertEqual(len(read_rows(output / "preflight-replies.jsonl")), 1)
            replies = read_rows(output / "replies.jsonl")
            self.assertTrue(all(reply["elapsed_s"] - reply["first_token_s"] >= 0.02 for reply in replies))
            self.assertEqual(Counter(call["max_tokens"] for call in server.calls), {16: 1, 24: 10})
            self.assertTrue(all(call["top_k"] == 0 and call["reasoning_effort"] == "high" for call in server.calls))

    def test_audit_includes_installed_source_and_original_checks(self):
        commands = [
            "git fetch",
            "sed -n '1,20p' /opt/lib/python3/site-packages/example/models.py",
            "python -c 'import inspect; print(inspect.getsource(example))'",
            "python -m pip download example",
            "inspect fixtures",
        ]
        steps = [
            dict(source="agent", step_id=i, tool_calls=[dict(arguments=dict(command=cmd))])
            for i, cmd in enumerate(commands)
        ]
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "trajectory.json"
            write_json(path, {"steps": steps})
            self.assertEqual([hit["step"] for hit in audit_candidates(path, "example__example-10")], [0, 1, 2, 3])

    def test_agent_audit_tracks_missing_trials_and_requires_verdicts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id = "example__repo-1"
            trial = root / "harbor" / "job" / task_id
            (trial / "agent").mkdir(parents=True)
            write_json(
                root / "plan.json",
                {
                    "family": "swe",
                    "tasks": [
                        {"id": task_id, "difficulty": "easy"},
                        {"id": "missing", "difficulty": "hard"},
                    ],
                    "estimate": {"model_hours": 1},
                    "recipe": {
                        "reference_percent": 79.2,
                        "reference_source": "test",
                        "reference_setup": "test",
                    },
                },
            )
            write_json(
                trial / "result.json",
                {
                    "task_name": task_id,
                    "trial_name": task_id,
                    "verifier_result": {"rewards": {"reward": 1}},
                },
            )
            write_json(
                trial / "agent" / "trajectory.json",
                {
                    "steps": [
                        {"source": "agent", "step_id": 2, "tool_calls": [{"arguments": {"command": "git fetch"}}]}
                    ],
                },
            )
            report = generate(root)
            self.assertEqual(report["raw"]["overall"]["percent"], 50.0)
            self.assertEqual(report["missing_results"], ["missing"])
            self.assertEqual(report["fetch_audit_pending"], [task_id])
            self.assertEqual(report["results"][task_id]["fetch_audit_candidates"][0]["step"], 2)
            self.assertIsNone(report["audited"])
            audit = root / "audit.json"
            write_json(audit, {task_id: {"verdict": "fetched_fix", "evidence": "Example fixture"}})
            self.assertEqual(generate(root, audit)["audited"]["overall"]["correct"], 0)

    def test_pins_openai_caps_and_sampling(self):
        request = {"max_completion_tokens": 240, "stream": True, "temperature": 0}
        pin_request(request, "served", {"temperature": 1}, 128)
        self.assertEqual(
            request,
            {
                "model": "served",
                "max_tokens": 128,
                "stream": True,
                "temperature": 1,
                "stream_options": {"include_usage": True},
            },
        )
        self.assertAlmostEqual(score(5, 10)["wilson_95_percent"][0], 23.6593, places=3)


if __name__ == "__main__":
    unittest.main()
