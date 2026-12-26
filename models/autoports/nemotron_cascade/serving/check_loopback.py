# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the complete client on loopback without importing the TT runtime."""

import contextlib
import io
import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import torch

from . import measure


class Server(ThreadingHTTPServer):
    request_queue_size = 32

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Completion)
        self.prefixes = {}
        self.lock = threading.Lock()
        self.arrivals = {}
        self.staggered = threading.Barrier(10)
        self.active = self.peak = self.mixed_at = 0
        self.calls = 0
        self.limit = 1048576

    def admit(self, payload):
        p = payload["prompt"]
        salt = payload.get("cache_salt")
        with self.lock:
            self.arrivals.setdefault(salt, threading.Event())
            self.calls += 1
            self.active += 1
            self.peak = max(self.active, self.peak)
            if len(p) == 32768:
                self.mixed_at = self.active - 1
                self.arrivals[salt].set()
            snapshots = self.prefixes.setdefault(salt, [])
            hit = max((len(k) for k in snapshots if p[: len(k)] == k), default=0)
            n = (len(p) - 1) // 128 * 128
            if n > hit:
                snapshots.append(p[:n])
            return hit, self.calls <= 10


class Completion(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": measure.SERVED, "max_model_len": self.server.limit}]}).encode()
        elif self.path == "/metrics":
            body = b"vllm:num_preemptions_total 0.0\n"
            body += b'vllm:request_queue_time_seconds_sum{engine="0"} 3.4e-6\n'
            body += b'vllm:request_queue_time_seconds_count{engine="0"} 2.0\n'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def event(self, payload):
        data = b"data: " + payload + b"\n\n"
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

    def do_POST(self):
        assert self.path == "/v1/completions"
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert payload["return_token_ids"] and payload["ignore_eos"] and payload["stream"]
        assert payload["stream_options"]["include_usage"] and not payload["add_special_tokens"]
        prompt = payload["prompt"]
        n = payload["max_tokens"]
        if n == 64 and len(prompt) == 2065:
            assert payload["seed"] == (1 << 58) + 125 and "temperature" not in payload
        cached, stagger = self.server.admit(payload)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        for j in range(n):
            token = (prompt[-1] + j + 1) % 131072
            choice = dict(token_ids=[token], prompt_token_ids=prompt if j == 0 else None)
            self.event(json.dumps({"choices": [choice]}).encode())
            if j == 0:
                if n in (512, 1024) and len(prompt) == 128:
                    assert self.server.arrivals[payload["cache_salt"]].wait(
                        timeout=20
                    ), "No long prompt joined the 16 decoders"
                elif stagger:
                    assert payload["temperature"] == 0
                    self.server.staggered.wait(timeout=20)
        usage = dict(prompt_tokens=len(prompt), completion_tokens=n, prompt_tokens_details=dict(cached_tokens=cached))
        self.event(json.dumps({"choices": [], "usage": usage}).encode())
        self.event(b"[DONE]")
        self.wfile.write(b"0\r\n\r\n")
        with self.server.lock:
            self.server.active -= 1


def echo_checks():
    class Response:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self, chunk_size):
            assert chunk_size == (None if self.headers else 8192)
            for j, p in enumerate(echoes):
                yield b"data: " + json.dumps(dict(choices=[dict(token_ids=[j], prompt_token_ids=p)])).encode()
            yield b'data: {"usage":{"prompt_tokens":2,"completion_tokens":2},"choices":[]}'
            yield b"data: [DONE]"

    response = Response()
    with patch.object(measure.requests, "post", return_value=response):
        for response.headers in ({}, {"Transfer-Encoding": "chunked"}):
            for echoes in ((None, None), ([4, 9], None), ([4, 8], [4, 8])):
                try:
                    measure.stream("test", [4, 8], 2)
                except ValueError as exc:
                    assert "prompt IDs" in str(exc)
                else:
                    raise AssertionError("Missed missing, corrupt or repeated prompt IDs")
            echoes = ([4, 8], None)
            assert measure.stream("test", [4, 8], 2)["tokens"] == [0, 1]


def check(directory, server):
    echo_checks()
    (directory / "sampling_counts.bin").write_bytes(bytes(16))

    metrics = measure.counters(directory)
    assert metrics["request_queue_time_seconds_sum"] == 3.4e-6
    assert metrics["request_queue_time_seconds_count"] == 2

    def case(mode, name, *extra):
        path = directory / (name + ".jsonl")
        argv = ["measure.py", mode, str(directory), str(path), *extra]
        with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
            measure.main()
        return [json.loads(line) for line in path.read_text().splitlines()]

    rows = case("probe", "first")
    assert server.peak == 10
    from .check_generator import check as check_generator

    class Greedy:
        def __init__(self):
            self.logits = torch.zeros(1, 1, 131072)

        def step(self, token):
            self.logits.zero_()
            self.logits[0, 0, (int(token) + 1) % 131072] = 1
            return self.logits

        def prefill(self, chunks, positions, slots, table):
            assert len(chunks[0]) <= 1024 and positions[0] % 1024 == 0
            self.end = positions[0] + len(chunks[0])
            return self.step(chunks[0][-1])

        def decode(self, tokens, positions, slots, table):
            assert positions[0] == self.end
            self.end += 1
            return self.step(tokens[0, 0])

    with contextlib.redirect_stdout(io.StringIO()):
        check_generator(Greedy(), measure.probe_cases(), rows[0]["rows"])

    assert len(rows[0]["rows"]) == 10 and rows[0]["rows"][0]["requested"] == 10400
    starts = [r["start"] for r in rows[0]["rows"]]
    assert max(starts) - min(starts) > 0.3
    assert rows[-2]["rows"][0]["cached"] == 29952
    assert rows[-1]["rows"][0]["cached"] == 0
    case("probe", "repeat", "--baseline", str(directory / "first.jsonl"))
    packed = case("packed", "packed")
    assert packed[0]["sampling_seed"] == packed[-1]["sampling_seed"][::-1]
    assert len(set(packed[0]["sampling_seed"])) == 16 and len(packed) == 18
    rows = case("cache", "cache")
    assert rows[1]["rows"][0]["cached"] == 4224
    assert len(rows[-1]["rows"]) == 8 and rows[-1]["sampling_seed"] == (1 << 58) + 125
    mixed, stagger = case("mixed", "mixed")
    assert stagger["active_on_arrival"] == 16
    assert stagger["rows"][0]["requested"] == 512
    assert len(stagger["tps_while_prompt_pending_after_finish"]) == 16
    assert mixed["clients"] == mixed["peak_decoding"] == 16
    assert 1 <= mixed["mean_decoding"] <= 16
    assert mixed["active_on_arrival"] == server.mixed_at == 16
    assert len(mixed["rows"]) == 17 and mixed["rows"][-1]["prompt"] == 32768
    assert len(mixed["tps_after_arrival"]) == 16
    assert mixed["min_tps"] == min(mixed["tps_each"]) > 0
    # A small context boundary exercises the exact-boundary exclusion, the
    # one-token request, and B1/B16 full windows without sending 16M inputs.
    with patch.object(server, "limit", 1536), patch.dict(measure.SPEC, prefill_lengths=[128, 1536]):
        sweep = case("sweep", "sweep")
        lookup = {row["name"]: row for row in sweep}
        assert "error" in lookup["B16-P1536"]
        assert len(lookup["B16-P1408-near-limit"]["rows"]) == 16
        assert lookup["B1-P1535-one-output"]["tps_per_user"] is None
        from .summary import report, wave

        seed = sweep[0]["seed"]
        quick = case("quick-sweep", "quick", "--prompt-seed", str(seed))
        assert all(req["seed"] == seed and "sampling_seed" not in req for req in quick)
        for i, row in enumerate(quick[:6]):
            assert row["rows"][0]["tokens"] == sweep[i]["rows"][0]["tokens"]
            assert row["rows"][0]["tokens"][0] == (measure.prompt(128, seed + i)[-1] + 1) % 131072
        assert [r["name"] for r in quick] == ["warmup", *(["128x128"] * 5), "B16-P128"]
        data = list(report(directory / "sweep.jsonl", {}, 1350))
        assert data[0]["name"] == "128x128" and data[-1]["host"] == 0
        one = next(r for r in data if r["name"] == "B1-P1535-one-output")
        assert one["active_tps_total"] is None and one["decode_intervals"] == 0
        many = next(r for r in data if r["name"] == "B16-P1408-near-limit")
        assert many["decode_intervals"] == 16 * 127 and many["active_tps_total"] >= many["tps_total"] - 1e-10
        fixture = [
            dict(start=0, times=[a, b], tokens=[9, 8], requested=2, cached=0)
            for a, b in ((8, 11), (1, 4), (2, 3), (4, 5))
        ]
        timing = wave(fixture)
        assert timing["active_decode_s"] == 7 and timing["between_decode_s"] == 3
        assert timing["active_tps_total"] == 4 / 7 and timing["ttft_max_ms"] == 8000
    try:
        measure.compare([dict(tokens=[4, 2])], [dict(tokens=[4, 3])])
    except AssertionError as exc:
        assert "token 1" in str(exc)
    else:
        raise AssertionError("Deliberate token corruption was missed")
    print(
        "Loopback passed: staggered 10, solo, accepted replay, cache, cold extension, mixed 16+1 and corrupt-ID detection"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with Server() as server, tempfile.TemporaryDirectory() as directory:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            with patch.object(measure, "API", f"http://127.0.0.1:{server.server_port}/v1"):
                check(Path(directory), server)
        finally:
            server.shutdown()
            thread.join()
