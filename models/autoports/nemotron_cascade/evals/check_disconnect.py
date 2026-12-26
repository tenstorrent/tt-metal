# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU fixture for agent timeout propagation and reply logging."""

import json
import socket
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import httpx
from relay import relay


def check():
    pending = threading.Event()
    closed = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, result):
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.respond({"data": [{"id": "stub"}]})

        def do_POST(self):
            obj = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if obj.get("wait"):
                self.connection.settimeout(5)
                pending.set()
                if not self.connection.recv(1):
                    closed.set()
                return
            self.respond(
                {
                    "id": "local",
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                }
            )

    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        out = Path(tmp)
        try:
            with relay(server.server_port, "stub", out, cancel_disconnected=True) as url:
                with socket.create_connection(("127.0.0.1", urlparse(url).port)) as sock:
                    data = json.dumps(dict(model="stub", wait=True)).encode()
                    header = f"POST /0/v1/chat/completions HTTP/1.0\r\nContent-Length: {len(data)}\r\n\r\n"
                    sock.sendall(header.encode() + data)
                    assert pending.wait(2)
                    t = time.perf_counter()
                assert closed.wait(2), "Cancelled client left the upstream request running"
                print(f"Disconnected within {(time.perf_counter()-t)*1000:.3f} ms")
                # These Unicode separators are legal inside a JSON string.
                # Only the record delimiter terminates a JSONL row.
                prompt = "first\u2028second\u2029third\u0085fourth"
                request = {"model": "stub", "messages": [{"role": "user", "content": prompt}]}
                answer = httpx.post(url + "/1/v1/chat/completions", json=request, trust_env=False)
                assert answer.raise_for_status().json()["choices"][0]["message"] == {"content": "ok"}
        finally:
            server.shutdown()
            thread.join()
        with (out / "replies.jsonl").open(encoding="utf-8") as stream:
            rows = list(map(json.loads, stream))
        assert len(rows) == 2
        cancelled, complete = sorted(rows, key=lambda r: r["task"])
        assert cancelled["client_disconnected"] and "usage" not in cancelled
        assert "client_disconnected" not in complete and complete["usage"]["completion_tokens"] == 1
        assert complete["request"]["messages"][0]["content"] == prompt
        assert prompt.encode() in (out / "replies.jsonl").read_bytes()
        print("Cancellation recorded and the next request completed")


if __name__ == "__main__":
    check()
