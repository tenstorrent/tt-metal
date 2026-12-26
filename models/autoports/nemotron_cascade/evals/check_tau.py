# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check exact τ³ transcript replay and isolation with a synthetic HTTP server."""

import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
from relay import read_replay, relay


def msg(role, content, **rest):
    return dict(role=role, content=content, **rest)


def function(name):
    return dict(id="item", type="function", function=dict(name=name, arguments="{}"))


class Fixture(BaseHTTPRequestHandler):
    def send_json(self, data):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        self.send_json(dict(data=[dict(id="fixture")]))

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append(payload)
        agent = payload["messages"][0]["content"].startswith("<instructions>")
        result = (
            msg("assistant", None, reasoning="agent history", tool_calls=[function("read")])
            if agent
            else msg("assistant", "answer", reasoning="user history")
        )
        response = dict(
            id="reply",
            choices=[dict(message=result, finish_reason="tool_calls" if agent else "stop")],
            usage=dict(prompt_tokens=2, completion_tokens=1),
        )
        if payload.get("return_token_ids"):
            response["prompt_token_ids"] = [2, len(payload["messages"])]
            response["choices"][0]["token_ids"] = [11]
        self.send_json(response)


def check(capture):
    with tempfile.TemporaryDirectory() as home, ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server:
        server.received = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with relay(
                server.server_port, "fixture", Path(home), tau_history=True, capture_ids=capture
            ) as url, httpx.Client(trust_env=False) as client:

                def send(i, history, temp=1.0):
                    msg = dict(messages=history, temperature=temp, model="fixture", seed=941997)
                    response = client.post(f"{url}/{i}/v1/chat/completions", json=msg).raise_for_status().json()
                    assert "prompt_token_ids" not in response and "token_ids" not in response["choices"][0]
                    payload = server.received[-1]
                    assert "chat_template_kwargs" not in payload
                    assert payload["seed"] == msg["seed"] and payload.get("return_token_ids", False) == capture
                    return [m.get("reasoning") for m in payload["messages"] if m.get("reasoning")]

                a = [msg("system", "<instructions>"), msg("assistant", "welcome"), msg("user", "question")]
                u = [msg("system", "# User Simulation Guidelines"), msg("user", "welcome")]
                u2 = u + [msg("assistant", "answer"), msg("user", "next")]

                def edited(call):
                    return a + [dict(role="assistant", tool_calls=[call]), msg("tool", "result", tool_call_id="item")]

                assert not send(1, a)
                assert not send(1, u)
                assert send(1, edited(function("read") | dict(name="read"))) == ["agent history"]
                assert send(1, u2) == ["user history"]
                assert not send(2, u2)
                assert not send(1, [msg("system", "judge")] + u2[1:], 0)
                assert not send(1, a)
                assert not send(1, edited(function("read") | dict(name="other")))
                assert not send(1, a)
                assert not send(1, edited(function("read") | dict(id="new")))
                assert not send(1, a)
                different = function("read")
                different["function"]["arguments"] = '{"k":1}'
                assert not send(1, edited(different))
                assert not send(1, u)
                assert not send(1, [u[0], msg("user", "changed")] + u2[2:])
                assert not send(1, u2)
            if capture:
                samples = list(read_replay(Path(home) / "replies.jsonl"))
                assert len(samples) == len(server.received)
                for (row, prompt, output), sent in zip(samples, server.received, strict=True):
                    assert prompt == [2, len(sent["messages"])] and output == [11] and row["request"] == sent
            print("Exact reasoning retention and persona, task, session, function, argument-history isolation passed")
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    check(False)
    check(True)
