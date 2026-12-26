# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Loopback-only response log, before any benchmark-side parsing or truncation."""

import json
import re
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx


@contextmanager
def relay(port, model, out):
    lock = threading.Lock()
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=7200) as upstream:
        models = upstream.get("/v1/models").raise_for_status().json()
        if model not in {row["id"] for row in models["data"]}:
            raise ValueError(f"{model} missing on port {port}")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                match = re.fullmatch(r"/([0-9]+|probe)/v1/chat/completions", self.path)
                if not match:
                    self.send_error(404)
                    return
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if payload["model"] != model:
                    self.send_error(400)
                    return
                task = match[1]
                start = time.monotonic()
                item = {"task": task, "request": payload, "timestamp": time.time()}
                try:
                    with upstream.stream("POST", "/v1/chat/completions", json=payload) as response:
                        self.send_response(response.status_code)
                        self.send_header("Content-Type", response.headers["content-type"])
                        self.end_headers()
                        item["status"] = response.status_code
                        if payload.get("stream") and response.is_success:
                            content = []
                            reasoning = []
                            for line in response.iter_lines():
                                self.wfile.write((line + "\n").encode())
                                self.wfile.flush()
                                if not line.startswith("data: ") or line == "data: [DONE]":
                                    continue
                                delta = json.loads(line[6:])
                                item["id"] = delta["id"]
                                if delta.get("usage"):
                                    item["usage"] = delta["usage"]
                                for choice in delta["choices"]:
                                    msg = choice.get("delta", {})
                                    text = msg.get("content") or ""
                                    thought = msg.get("reasoning") or msg.get("reasoning_content") or ""
                                    if (text or thought) and "ttft" not in item:
                                        item["ttft"] = time.monotonic() - start
                                    content.append(text)
                                    reasoning.append(thought)
                                    if choice.get("finish_reason"):
                                        item["finish_reason"] = choice["finish_reason"]
                            item["message"] = {"content": "".join(content), "reasoning": "".join(reasoning)}
                        else:
                            data = response.read()
                            self.wfile.write(data)
                            result = json.loads(data)
                            if response.is_success:
                                choice = result["choices"][0]
                                item.update(
                                    id=result["id"],
                                    message=choice["message"],
                                    usage=result["usage"],
                                    finish_reason=choice["finish_reason"],
                                )
                            else:
                                item["error"] = result
                finally:
                    item["elapsed"] = time.monotonic() - start
                    with lock, (out / "replies.jsonl").open("a") as f:
                        print(json.dumps(item, ensure_ascii=False), file=f)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join()
