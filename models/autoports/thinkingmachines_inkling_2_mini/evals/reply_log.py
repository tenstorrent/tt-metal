# SPDX-License-Identifier: Apache-2.0

import contextlib
import http.client
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


def reasoning(message):
    return message.get("reasoning") or message.get("reasoning_content") or ""


def log_line(path, item):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def pin_request(payload, model, sampling, cap):
    payload["model"] = model
    payload.update(sampling)
    if os.environ.get("INKLING_CAPTURE_IDS") == "1":
        payload["return_token_ids"] = True
    requested_cap = payload.pop("max_completion_tokens", None)
    if requested_cap is None:
        requested_cap = payload.get("max_tokens")
    payload["max_tokens"] = min(cap, requested_cap) if requested_cap is not None else cap
    if payload.get("stream"):
        payload["stream_options"] = {"include_usage": True}


class Reply:
    def __init__(self):
        self.id = None
        self.usage = None
        self.finish_reason = None
        self.first_token_s = None
        self.done = False
        self.content = []
        self.reasoning = []
        self.tool_calls = []
        self.prompt_token_ids = None
        self.token_ids = []

    def accept(self, item, elapsed):
        self.id = item.get("id") or self.id
        self.usage = item.get("usage") or self.usage
        prompt_ids = item.get("prompt_token_ids")
        if prompt_ids is not None:
            if self.prompt_token_ids is not None and self.prompt_token_ids != prompt_ids:
                raise ValueError("Conflicting prompt IDs in a single reply")
            self.prompt_token_ids = prompt_ids
        for choice in item.get("choices", []):
            self.token_ids.extend(choice.get("token_ids") or [])
            self.finish_reason = choice.get("finish_reason") or self.finish_reason
            message = choice.get("delta") or choice.get("message") or {}
            content = message.get("content")
            thought = reasoning(message)
            tools = message.get("tool_calls")
            if content:
                self.content.append(content)
            if thought:
                self.reasoning.append(thought)
            if tools:
                self.tool_calls.extend(tools)
            if self.first_token_s is None and (content or thought or tools):
                self.first_token_s = elapsed

    def as_dict(self):
        return {
            "response_id": self.id,
            "usage": self.usage,
            "finish_reason": self.finish_reason,
            "first_token_s": self.first_token_s,
            "stream_done": self.done,
            "content": "".join(self.content),
            "reasoning": "".join(self.reasoning),
            "tool_calls": self.tool_calls,
            **(
                {"prompt_token_ids": self.prompt_token_ids, "token_ids": self.token_ids}
                if self.prompt_token_ids is not None or self.token_ids
                else {}
            ),
        }


@contextlib.contextmanager
def proxy(upstream, bind, model, sampling, cap, directory, timeout, upstream_key):
    target = urlsplit(upstream)
    if target.scheme not in ("http", "https") or not target.hostname:
        raise ValueError("Upstream must be an HTTP(S) URL.")
    if target.username or target.password or target.query or target.fragment:
        raise ValueError("Upstream URL must omit authentication, query and fragment.")
    listener_key = secrets.token_urlsafe(24)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, _format, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            if self.headers.get("Authorization") != f"Bearer {listener_key}":
                self.send_error(401)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 64 * 1024 * 1024:
                self.send_error(413)
                return
            try:
                payload = json.loads(self.rfile.read(length))
                pin_request(payload, model, sampling, cap)
            except (ValueError, TypeError, AttributeError):
                self.send_error(400)
                return

            clock_start = time.monotonic()
            reply = Reply()
            headers = {"Content-Type": "application/json"}
            if upstream_key:
                headers["Authorization"] = f"Bearer {upstream_key}"
            kind = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
            connection = kind(target.hostname, target.port, timeout=timeout)
            sent_headers = False
            failure = None
            status = None
            error_body = None
            try:
                connection.request("POST", target.path.rstrip("/") + "/chat/completions", json.dumps(payload), headers)
                response = connection.getresponse()
                status = response.status
                media_type = response.headers.get("Content-Type", "application/json")
                streaming = "text/event-stream" in media_type
                self.send_response(status)
                self.send_header("Content-Type", media_type)
                self.end_headers()
                sent_headers = True
                if streaming:
                    while line := response.readline():
                        timestamp = time.monotonic() - clock_start
                        self.wfile.write(line)
                        self.wfile.flush()
                        if line.startswith(b"data:"):
                            data = line[5:].strip()
                            if data == b"[DONE]":
                                reply.done = True
                            else:
                                reply.accept(json.loads(data), timestamp)
                else:
                    body = response.read()
                    self.wfile.write(body)
                    if status == 200:
                        reply.accept(json.loads(body), time.monotonic() - clock_start)
                        reply.first_token_s = None
                    else:
                        error_body = body.decode("utf-8", errors="replace")
            except (OSError, http.client.HTTPException, ValueError, TypeError) as error:
                failure = type(error).__name__
                if not sent_headers:
                    self.send_error(502)
            finally:
                connection.close()
                messages = payload.get("messages", [])
                row = {
                    **reply.as_dict(),
                    "task_id": self.headers.get("X-Eval-Task"),
                    "session_id": self.headers.get("X-Session-ID"),
                    "status": status,
                    "error": failure,
                    "error_body": error_body,
                    "max_tokens": payload["max_tokens"],
                    "stream": bool(payload.get("stream")),
                    "input_assistant_turns": sum(m.get("role") == "assistant" for m in messages),
                    "input_assistant_reasoning_turns": sum(
                        m.get("role") == "assistant" and bool(reasoning(m)) for m in messages
                    ),
                    "elapsed_s": time.monotonic() - clock_start,
                }
                filename = "preflight-replies.jsonl" if row["task_id"] == "preflight" else "replies.jsonl"
                with lock:
                    log_line(directory / filename, row)

    with ThreadingHTTPServer(bind, Handler) as server:
        server.daemon_threads = False
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_address, listener_key
        finally:
            server.shutdown()
            thread.join()
