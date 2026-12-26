# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Loopback-only response log, before any benchmark-side parsing or truncation."""

import asyncio
import json
import re
import socket
import threading
import time
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

if __package__:
    from .tau_probe import History
else:
    from tau_probe import History


def read_replay(path):
    """Reconstruct consecutive logged trial requests with exact server token IDs."""
    previous = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            task = row["task"]
            if task == "probe" or row.get("status") != 200:
                continue
            prefix = row["prompt_prefix_length"]
            prior = previous.get(task, [])
            if not 0 <= prefix <= len(prior):
                raise ValueError(f"Invalid prompt prefix in {row['id']}")
            prompt = prior[:prefix] + row["prompt_suffix_ids"]
            emitted = row["token_ids"]
            if len(prompt) != row["usage"]["prompt_tokens"] or len(emitted) != row["usage"]["completion_tokens"]:
                raise ValueError(f"Server token IDs disagree with usage in {row['id']}")
            previous[task] = prompt
            yield row, prompt, emitted


async def terminal_post(port, payload, client):
    """Close a pending upstream request when the timed agent's socket closes."""
    loop = asyncio.get_running_loop()
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=7200) as http:
        pending = asyncio.create_task(http.post("/v1/chat/completions", json=payload))

        def readable():
            try:
                data = client.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            except BlockingIOError:
                return
            except ConnectionError:
                data = b""
            loop.remove_reader(client)
            if not data:
                pending.cancel()

        loop.add_reader(client, readable)
        try:
            return await pending
        finally:
            loop.remove_reader(client)


@contextmanager
def relay(port, model, out, *, capture_ids=False, stream_ids=False, cancel_disconnected=False, tau_history=False):
    history = History() if tau_history else None
    previous = {}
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
                capture = stream_ids if payload.get("stream") else capture_ids and task != "probe"
                if capture:
                    payload["return_token_ids"] = True
                start = time.monotonic()
                item = {"task": task, "request": payload, "timestamp": time.time()}
                if history is not None and task != "probe":
                    item["history_restored"] = history.restore(task, payload)
                try:
                    if cancel_disconnected and not payload.get("stream"):
                        try:
                            manager = nullcontext(asyncio.run(terminal_post(port, payload, self.connection)))
                        except asyncio.CancelledError:
                            item["client_disconnected"] = True
                            return
                    else:
                        manager = upstream.stream("POST", "/v1/chat/completions", json=payload)
                    with manager as response:
                        item["status"] = response.status_code
                        if payload.get("stream") and response.is_success:
                            self.send_response(response.status_code)
                            self.send_header("Content-Type", response.headers["content-type"])
                            self.end_headers()
                            content = []
                            reasoning = []
                            if capture:
                                emitted = []
                                prompt = None
                            for line in response.iter_lines():
                                self.wfile.write((line + "\n").encode())
                                self.wfile.flush()
                                if not line.startswith("data: ") or line == "data: [DONE]":
                                    continue
                                delta = json.loads(line[6:])
                                item["id"] = delta["id"]
                                if capture and delta.get("prompt_token_ids") is not None:
                                    if prompt is not None:
                                        raise ValueError("Repeated prompt metadata in chat stream")
                                    prompt = delta["prompt_token_ids"]
                                if delta.get("usage"):
                                    item["usage"] = delta["usage"]
                                for choice in delta["choices"]:
                                    if capture:
                                        # Include empty deltas and the stop-bearing chunk.
                                        emitted.extend(choice.get("token_ids") or ())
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
                            if capture:
                                item.update(prompt_prefix_length=0, prompt_suffix_ids=prompt, token_ids=emitted)
                        else:
                            data = response.read()
                            result = json.loads(data)
                            if capture and response.is_success:
                                # The stock agent sees its ordinary response. Keep the IDs
                                # only in the local log, keyed by the original request.
                                prompt = result.pop("prompt_token_ids", None)
                                emitted = result["choices"][0].pop("token_ids", None)
                                if prompt is not None and emitted is not None:
                                    prior = previous.get(task, [])
                                    prefix = next(
                                        (i for i, (a, b) in enumerate(zip(prior, prompt)) if a != b),
                                        min(len(prior), len(prompt)),
                                    )
                                    previous[task] = prompt
                                    item.update(
                                        prompt_prefix_length=prefix,
                                        prompt_suffix_ids=prompt[prefix:],
                                        token_ids=emitted,
                                    )
                                data = json.dumps(result, ensure_ascii=False).encode()
                            if response.is_success:
                                choice = result["choices"][0]
                                if history is not None and task != "probe":
                                    history.save(task, payload, choice["message"])
                                item.update(
                                    id=result["id"],
                                    message=choice["message"],
                                    usage=result["usage"],
                                    finish_reason=choice["finish_reason"],
                                )
                            else:
                                item["error"] = result
                            self.send_response(response.status_code)
                            self.send_header("Content-Type", response.headers["content-type"])
                            self.end_headers()
                            self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    item["client_disconnected"] = True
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
