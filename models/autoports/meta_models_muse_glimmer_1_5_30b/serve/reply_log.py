# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Every reply the server sends, one JSON line each, in $MUSE_REPLY_LOG (vLLM `--middleware reply_log.ReplyLog`).

Eval harnesses keep only parts of what the model wrote. Each line holds the response id, finish reasons, token counts,
the whole reasoning, answer and tool calls, the sampling parameters, and timing (first and last byte). Streams pass
through untouched, chunk by chunk; parsing and writing happen on a thread after the last one. A client that went away
is logged too (`"complete": false`). MUSE_REPLY_LOG_REQUESTS=1 stores whole requests instead of their size and tail.

A log that cannot be written (a full disk) never touches the serving: the thread tries again after 1 s, then less often,
up to once a minute, holding at most MUSE_REPLY_LOG_MB (default 64) of replies. What comes on top is dropped and counted;
the count is in the server log and, as `"dropped"`, in the first line written after.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import queue
import threading
import time

logger = logging.getLogger("vllm.reply_log")
PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages")


def merge_stream(raw: str) -> dict:
    """A chat or completion SSE stream -> the body the same request returns without streaming."""
    out, choices = {}, {}
    for line in raw.splitlines():
        if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
            continue
        event = json.loads(line[5:])
        if "choices" not in event:  # /v1/responses, /v1/messages, errors: keep the events
            out.setdefault("events", []).append(event)
            continue
        out.setdefault("id", event.get("id"))
        if event.get("usage"):
            out["usage"] = event["usage"]
        for c in event["choices"]:
            to = choices.setdefault(c["index"], {"index": c["index"], "finish_reason": None, "message": {}})
            to["finish_reason"] = c.get("finish_reason") or to["finish_reason"]
            delta = c.get("delta") or {"content": c.get("text")}
            for k, v in delta.items():
                if k == "tool_calls":
                    calls = to["message"].setdefault("tool_calls", [])
                    for t in v or []:
                        while len(calls) <= t["index"]:
                            calls.append({"id": None, "function": {"name": "", "arguments": ""}})
                        call, fn = calls[t["index"]], t.get("function") or {}
                        call["id"] = t.get("id") or call["id"]
                        for part in ("name", "arguments"):
                            call["function"][part] += fn.get(part) or ""
                elif isinstance(v, str) and k != "role":
                    to["message"][k] = to["message"].get(k, "") + v
    out["choices"] = [choices[i] for i in sorted(choices)]
    return out


class ReplyLog:
    def __init__(self, app):
        self.app, self.path = app, os.environ.get("MUSE_REPLY_LOG")
        self.whole = os.environ.get("MUSE_REPLY_LOG_REQUESTS") == "1"
        self.limit = int(float(os.environ.get("MUSE_REPLY_LOG_MB", 64)) * 1e6)
        self.queue = queue.SimpleQueue()
        self.lock = threading.Lock()
        self.held = self.dropped = 0  # bytes waiting to be written; replies lost since the last line
        self.waits = (1, 60)  # seconds before the first further try and at most
        if self.path:
            threading.Thread(target=self._write, daemon=True, name="reply-log").start()

    async def __call__(self, scope, receive, send):
        if not self.path or scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in PATHS:
            return await self.app(scope, receive, send)
        rec = dict(path=scope["path"], start=time.time(), status=None, first=None, end=None, complete=False)
        body, reply = [], []

        async def receive_(*args):
            message = await receive(*args)
            if message["type"] == "http.request":
                body.append(message.get("body", b""))
            return message

        async def send_(message):
            await send(message)
            if message["type"] == "http.response.start":
                rec["status"] = message["status"]
            elif message["type"] == "http.response.body":
                if message.get("body"):
                    rec["first"] = rec["first"] or time.time()
                    reply.append(message["body"])
                rec["complete"] = not message.get("more_body", False)

        try:
            await self.app(scope, receive_, send_)
        finally:
            rec["end"] = time.time()
            self._put(rec, body, reply)

    def _put(self, rec, body, reply):
        size = sum(map(len, body)) + sum(map(len, reply))
        with self.lock:
            fits = self.held + size <= self.limit
            self.held += size if fits else 0
            self.dropped += not fits
        if fits:
            self.queue.put((rec, body, reply, size))

    def _write(self):
        file = None
        while True:
            rec, body, reply, size = self.queue.get()
            line = self._line(rec, b"".join(body), b"".join(reply))
            del rec, body, reply
            wait, longest = self.waits
            while True:
                try:
                    file = file or open(self.path, "ab", buffering=0)
                    self._append(file, line)
                    break
                except Exception as e:
                    if wait == self.waits[0]:
                        logger.warning("the reply log %s cannot be written, trying on: %r", self.path, e)
                    if file:  # opened anew: the path may have been moved or mounted meanwhile
                        with contextlib.suppress(OSError):
                            file.close()
                    file = None
                    time.sleep(wait)
                    wait = min(2 * wait, longest)
            with self.lock:
                self.held -= size

    def _line(self, rec, body, reply) -> bytes:
        try:
            rec = self._record(dict(rec), body, reply)
            return json.dumps(rec, ensure_ascii=False).encode() + b"\n"
        except Exception as e:  # a reply that cannot be parsed is still kept
            return json.dumps({**rec, "log_error": repr(e), "raw": reply.decode("utf-8", "replace")}).encode() + b"\n"

    def _append(self, file, line: bytes):
        """The whole line or, as far as the file allows it, nothing."""
        with self.lock:
            dropped = self.dropped
        if dropped:
            line = b'{"dropped": %d, ' % dropped + line[1:]
        start, done = os.fstat(file.fileno()).st_size, 0
        try:
            while done < len(line):
                done += file.write(memoryview(line)[done:])
        except OSError:
            if done:
                os.truncate(file.fileno(), start)
            raise
        if dropped:
            logger.warning("the reply log is written again; %d replies were dropped", dropped)
            with self.lock:
                self.dropped -= dropped

    def _record(self, rec, body, reply):
        req = json.loads(body)
        text = reply.decode("utf-8", "replace")
        rec["response"] = merge_stream(text) if text.lstrip().startswith(("data:", "event:")) else json.loads(text)
        if self.whole:
            rec["request"] = req
        else:
            prompt = json.dumps(req.get("messages", req.get("prompt", req.get("input"))), ensure_ascii=False)
            kept = {k: v for k, v in req.items() if k not in ("messages", "prompt", "input", "tools")}
            kept.update(
                n_messages=len(req.get("messages") or []), n_tools=len(req.get("tools") or []),
                prompt_chars=len(prompt), prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                prompt_tail=prompt[-500:],
            )  # fmt: skip
            rec["request"] = kept
        return rec
