# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the GPQA client with a synthetic local stream and the frozen prompts."""

import argparse
import contextlib
import io
import json
import statistics
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from evaluate import ask, run
from gpqa_protocol import MAX_TOKENS, USERS, validate_request
from relay import read_replay, relay
from review_gpqa import audit


class Stream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if self.path == "/v1/models":
            self.wfile.write(b'{"data":[{"id":"fixture"}]}')
        else:
            assert self.path == "/metrics"

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        capture = request.get("return_token_ids", False)
        assert request["temperature"] == 1 and request["top_p"] == 0.95 and request["top_k"] == -1
        assert request["stream"] and not request.get("chat_template_kwargs")
        assert request["max_tokens"] in (8, MAX_TOKENS)
        n = self.server.n
        assert capture or n > 1
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(**kw):
            data = json.dumps(dict(id="fixture", **kw))
            return ("data: " + data + "\n\n").encode()

        def choice(message, ids, finish=None):
            row = dict(index=0, delta=message, finish_reason=finish)
            if capture:
                row["token_ids"] = ids
            return row

        initial = dict(choices=[dict(index=0, delta={"role": "assistant"})])
        if capture:
            initial["prompt_token_ids"] = list(range(10))
        data = event(**initial)
        data += event(choices=[choice({"reasoning": "x"}, [778])]) * n
        data += event(choices=[choice({}, [13])])
        data += event(choices=[choice({"content": "Answer: A"}, [4401, 14, 92])])
        data += event(choices=[choice({}, [11], "stop")])
        data += event(choices=[], usage=dict(prompt_tokens=10, completion_tokens=n + 5, total_tokens=n + 15))
        self.wfile.write(data + b"data: [DONE]\n\n")


def negative_checks(config, record):
    for change in ("users", "protocol", "max_tokens", "ids", "sampling"):
        run_copy, row = json.loads(json.dumps((config, record)))
        if change == "users":
            run_copy["users"] += 1
        elif change == "protocol":
            del run_copy["gpqa_protocol"]
        elif change == "max_tokens":
            row["request"]["max_tokens"] = 65536
        elif change == "ids":
            row["token_ids"].pop()
        else:
            row["request"]["temperature"] = 0
        try:
            validate_request(run_copy, row)
        except AssertionError:
            continue
        raise AssertionError(f"Accepted invalid {change}")


def trial(server, directory):
    server.n = 1
    counts = directory / "sampling_counts.bin"
    counts.write_bytes(bytes(16))
    (directory / "job.log").write_text("0" * 40 + "\n")
    script = directory / "models/autoports/nemotron_cascade/serving/serve.sh"
    script.parent.mkdir(parents=True)
    script.write_text("# Unexecuted CPU fixture.\n")
    for suite, n in (("gpqa10", 10), ("gpqa198", 198)):
        out = directory / suite
        options = argparse.Namespace(
            suite=suite,
            out=out,
            counts=counts,
            port=server.server_port,
            users=USERS,
            csv=None,
            harness_git="0" * 40,
            model="fixture",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            run(options)
        config = json.loads((out / "run.json").read_text())
        rows = list(read_replay(out / "replies.jsonl"))
        assert len(rows) == n
        assert sorted(int(r["task"]) for r, _, _ in rows) == list(range(n))
        for r, prompt, emitted in rows:
            assert prompt == list(range(10))
            assert emitted == [778, 13, 4401, 14, 92, 11]
            assert r["message"] == {"content": "Answer: A", "reasoning": "x"}
            assert r["ttft"] > 0 and r["finish_reason"] == "stop"
        negative_checks(config, rows[0][0])
        report = audit(out)
        assert report["complete"] and report["counts"]["matching_final_line"] == n
        print(f"{suite}: {n} prompt hashes, messages, ID sequences and grades validated")


def bench(server, directory, events):
    server.n = events
    times = {False: [], True: []}
    sizes = {}
    for index, capture in enumerate((False, True, True, False, False, True)):
        out = directory / str(index)
        out.mkdir()
        with relay(server.server_port, "fixture", out, stream_ids=capture) as url:
            begin = time.perf_counter()
            answer = ask(url + "/0/v1", "fixture", "Fixture", MAX_TOKENS)
            times[capture].append((time.perf_counter() - begin) * 1e6 / events)
            assert answer == "Answer: A"
        sizes[capture] = (out / "replies.jsonl").stat().st_size
    print("Loopback median us/event", {k: round(statistics.median(v), 3) for k, v in times.items()})
    print("Logged bytes", sizes, "for", events, "reasoning events")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=int, default=0)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", 0), Stream) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            trial(server, Path(temp))
            if args.bench:
                bench(server, Path(temp), args.bench)
        finally:
            server.shutdown()
            thread.join()
