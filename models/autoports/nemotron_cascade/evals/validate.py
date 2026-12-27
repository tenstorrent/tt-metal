# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Offline harness checks. Uses a loopback fixture, never a model or hardware."""

import argparse
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from evaluate import ask, grade
from prepare import TASKS, WORK
from relay import read_replay, relay
from score import flags, wilson
from trials import jobs, trial, worker


class Fixture(BaseHTTPRequestHandler):
    def send_json(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def do_GET(self):
        assert self.path == "/v1/models"
        self.send_json(dict(data=[dict(id="fixture")]))

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert data["model"] == "fixture" and data["temperature"] == 1.0 and data["top_p"] == 0.95
        base = dict(id="chatcmpl-fixture", model="fixture", created=int(time.time()))
        usage = dict(prompt_tokens=10, completion_tokens=8, total_tokens=18)
        if data.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, reason in (({"reasoning": "fixture"}, None), ({"content": "Answer: A"}, "stop")):
                chunk = dict(base, choices=[dict(delta=delta, finish_reason=reason)])
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            chunk = dict(base, usage=usage, choices=[])
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
        else:
            assert data["tools"][0]["function"]["name"] == "bash"
            assert data["return_token_ids"]
            final = any(m["role"] == "assistant" for m in data["messages"])
            command = json.dumps({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" if final else "echo probe"})
            call = dict(id="call_0", type="function", function=dict(name="bash", arguments=command))
            message = dict(role="assistant", content="", reasoning="fixture", tool_calls=[call])
            self.send_json(
                dict(
                    base,
                    object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason="tool_calls", token_ids=list(range(8)))],
                    prompt_token_ids=list(range(9)) + [12 if final else 9],
                    usage=usage,
                )
            )


def check_images():
    from trials import docker

    with Path(__file__).with_name("images.jsonl").open() as stream:
        original = list(map(json.loads, stream))
    frozen = {row["id"]: row for row in original}
    assert len(frozen) == len(original) == 42
    selected = jobs("swe2") + jobs("swe30") + jobs("terminal")
    assert len(selected) == len(frozen) and {row["id"] for row in selected} == frozen.keys()
    names = [row["image"] for row in selected]
    observed = docker("image", "inspect", "--format", "{{.Id}}", *names).splitlines()
    for task, digest in zip(selected, observed, strict=True):
        row = frozen[task["id"]]
        assert task["image"] == row["image"] and digest == row["digest"], task["id"]
    print("All 42 local Pro and Terminal images match the frozen digests", flush=True)


def validate(docker):
    assert [len(jobs(s)) for s in ("swe2", "swe30", "terminal", "tau")] == [2, 30, 10, 20]
    assert not set(TASKS["swe"]["short"]) & set(TASKS["swe"]["long"])
    assert sorted(TASKS["gpqa"]["long_rows"]) == list(range(198))
    assert len(TASKS["gpqa"]["short"]) == 10
    assert not grade("Answer: B\nAnswer: C", "B")
    assert round(wilson(159, 198)["ci95"][0], 2) == 74.21
    assert "cap" in set(flags({"status": 200, "finish_reason": "length"}))
    run = Path(tempfile.mkdtemp(dir=WORK, prefix="self-test-"))
    print(run, flush=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with relay(server.server_port, "fixture", run, capture_ids=True) as url:
                result = ask(url + "/probe/v1", "fixture", "test", 8)
                assert grade(result, "A")
                reply = json.loads((run / "replies.jsonl").read_text())
                assert reply["finish_reason"] == "stop" and reply["usage"]["total_tokens"] == 18 and reply["ttft"] > 0
                for n, s in enumerate(("swe2", "terminal")):
                    job = jobs(s)[0]
                    job.update(model="fixture", url=f"{url}/{n}/v1", timeout=90)
                    out = run / s
                    out.mkdir()
                    if docker and s == "swe2":
                        assert not trial(job, out)
                        assert json.loads((out / "result.json").read_text())["exit_status"] == "Submitted"
                        with (run / "replies.jsonl").open(encoding="utf-8") as stream:
                            turns = list(map(json.loads, stream))
                        ids = list(read_replay(run / "replies.jsonl"))
                        assert len(ids) == 2 and ids[-1][0]["prompt_prefix_length"] == 9
                        assert ids[0][1] == list(range(10)) and ids[-1][1] == list(range(9)) + [12]
                        assert ids[-1][2] == list(range(8))
                        assert len(turns) == 3 and turns[-1]["request"]["messages"][-1]["role"] == "tool"
                        assert turns[-1]["request"]["messages"][-2]["reasoning_content"] == "fixture"
                    else:
                        worker(dict(job, validate=True, container="fixture", cwd="/app"), out)
                for domain, ids in TASKS["tau3"]["base"].items():
                    out = run / domain
                    out.mkdir()
                    result = worker(
                        dict(
                            kind="tau",
                            domain=domain,
                            ids=ids,
                            seed=TASKS["seed"],
                            model="fixture",
                            url=url + "/0/v1",
                            validate=True,
                        ),
                        out,
                    )
                    assert result["count"] == len(ids)
        finally:
            server.shutdown()
            thread.join()
    print("Harness checks passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docker", action="store_true")
    p.add_argument(
        "--check-images", action="store_true", help="Check all frozen local image IDs without launching them"
    )
    options = p.parse_args()
    if options.check_images:
        check_images()
    validate(options.docker)
