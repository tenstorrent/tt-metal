# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``demo/server.py`` without a device: its engine, reply parsing and HTTP surface over a scripted stand-in for
:class:`GLM53TracedDecoder` (the same step API: ``restart``, ``prefill``, ``post_steps``, ``read_step``), with the
checkpoint's tokenizer and chat template.

Run::

    pytest models/experimental/glm53/tests/test_server.py
"""

from __future__ import annotations

import http.client
import json
import threading

import pytest

from models.experimental.glm53.demo import server as srv
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, SNAPSHOT

pytestmark = CHECKPOINT_SKIP


class FakeDecoder:
    """Replies with ``script(prompt)`` (ids), then the first stop token forever. ``seq`` is the sequence the cache
    holds (``seq[i]`` the token at position ``i``); the verify step commits two tokens on every other step."""

    def __init__(self, script, stop: int, max_seq: int = 1024, verify: bool = True):
        self.script, self.stop, self.verify = script, stop, verify
        self.max_pos = max_seq - (4 if verify else 2)
        self.pos, self.ready, self.seq = 0, [], []
        self.loop_pending = False
        self.restarts: list[int] = []
        self.fed: list[int] = []  # tokens each prefill fed
        self.outstanding = self.max_outstanding = self.steps = 0

    def restart(self, pos: int) -> None:
        self.pos, self.ready, self.loop_pending = pos, [], False
        self.restarts.append(pos)

    def _next(self) -> int:
        reply = self.script(self.seq[: self.prompt_len])
        k = len(self.seq) - self.prompt_len
        return reply[k] if k < len(reply) else self.stop

    def prefill(self, ids: list[int]) -> int:
        assert self.pos + len(ids) <= self.max_pos
        self.seq = self.seq[: self.pos] + list(ids)
        self.prompt_len = len(self.seq)
        self.fed.append(len(ids))
        t = self._next()
        self.seq.append(t)
        self.pos = len(self.seq) - 1
        self.loop_pending = True
        return t

    def post_steps(self, k: int) -> None:
        assert self.loop_pending and k > 0
        self.outstanding += k
        self.max_outstanding = max(self.max_outstanding, self.outstanding)

    def read_step(self) -> list[int]:
        assert self.outstanding > 0, "read a step that was never posted"
        self.outstanding -= 1
        self.steps += 1
        got = []
        for _ in range(2 if self.verify and self.steps % 2 else 1):
            assert len(self.seq) < self.max_pos
            got.append(self._next())
            self.seq.append(got[-1])
        self.pos = len(self.seq) - 1
        return got


@pytest.fixture(scope="module")
def tok():
    from models.experimental.glm53.tt.tokenizer_chat import load_tokenizer

    return load_tokenizer(SNAPSHOT)


@pytest.fixture
def make(tok):
    """``make(reply_text_or_fn, **engine)`` -> (api, fake decoder), the engine running on a thread."""
    started = []

    def build(reply, ahead: int = 4, max_seq: int = 1024, verify: bool = True, max_new: int = 256):
        fn = reply if callable(reply) else (lambda prompt: tok.encode(reply))
        dec = FakeDecoder(fn, tok.stop_token_ids[1], max_seq, verify)  # <|user|> ends a turn
        engine = srv.Engine(dec, None, ahead)
        api = srv.GenerationServer(tok, engine, "glm-5.3", max_new, None)
        t = threading.Thread(target=engine.run, daemon=True)
        t.start()
        started.append((engine, t))
        return api, dec

    yield build
    for engine, t in started:
        engine.stop()
        t.join(5)


def run(api, body, user="u", stream=None):
    deltas = []
    stats = api.generate(user, body, lambda r, c: deltas.append((r, c)), "req", lambda: False)
    return stats, deltas


def chat(*turns):
    return {"messages": [{"role": r, "content": c} for r, c in turns]}


def test_reasoning_content_and_usage(make, tok):
    api, dec = make("Rayleigh scattering.</think>The sky scatters blue light most.")
    stats, deltas = run(api, chat(("user", "Why is the sky blue?")))
    assert stats["reasoning_content"] == "Rayleigh scattering."
    assert stats["content"] == "The sky scatters blue light most."
    assert stats["finish_reason"] == "stop" and stats["tool_calls"] == []
    assert "".join(r for r, _ in deltas) == stats["reasoning_content"]
    assert "".join(c for _, c in deltas) == stats["content"]
    prompt = tok.encode_chat([{"role": "user", "content": "Why is the sky blue?"}])
    assert stats["cached_tokens"] == 0 and stats["prompt_tokens"] == len(prompt)
    assert stats["completion_tokens"] == len(
        tok.encode("Rayleigh scattering.</think>The sky scatters blue light most.")
    )
    assert dec.max_outstanding <= 4


def test_next_turn_reuses_the_cache(make, tok):
    api, dec = make("Hmm.</think>Hello there.")
    first = chat(("user", "Hi"))
    s1, _ = run(api, first)
    follow_up = {
        "messages": first["messages"]
        + [
            {"role": "assistant", "content": s1["content"], "reasoning_content": s1["reasoning_content"]},
            {"role": "user", "content": "And again?"},
        ]
    }
    s2, _ = run(api, follow_up)
    full = tok.encode_chat(follow_up["messages"])
    # everything up to the reply's last token is cached: the reply rendered back is the tokens generated
    assert s2["cached_tokens"] >= len(tok.encode_chat(first["messages"])) + s1["completion_tokens"] - 1
    assert s2["cached_tokens"] + s2["prompt_tokens"] == len(full)
    assert dec.restarts[-1] == s2["cached_tokens"]
    # another conversation restarts after the shared template header
    other = chat(("user", "Something else entirely"))
    s3, _ = run(api, other, user="other")
    header = srv.common_prefix(full, tok.encode_chat(other["messages"]))
    assert 0 < header < len(full) // 2 and s3["cached_tokens"] == header


def test_tool_calls(make):
    reply = (
        "Check weather.</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
    )
    api, _ = make(reply)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    stats, deltas = run(api, {**chat(("user", "Weather in Paris?")), "tools": tools})
    assert stats["finish_reason"] == "tool_calls"
    (call,) = stats["tool_calls"]
    assert call["type"] == "function" and call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert stats["content"] == "" and all("<tool_call>" not in c for _, c in deltas)
    # the call goes back to the template with its arguments as an object
    msgs = srv.normalized_messages(
        {
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": None, "tool_calls": stats["tool_calls"]},
                {"role": "tool", "tool_call_id": call["id"], "content": "18C"},
            ]
        }
    )
    assert msgs[1]["tool_calls"] == [{"name": "get_weather", "arguments": {"city": "Paris"}}]


def test_max_tokens_and_stop_strings(make):
    api, dec = make(".</think>one two three four five six seven eight nine ten")
    stats, _ = run(api, {**chat(("user", "count")), "max_tokens": 5})
    assert stats["finish_reason"] == "length" and stats["completion_tokens"] == 5
    stats, _ = run(api, {**chat(("user", "count")), "stop": [" four"]})
    assert stats["content"] == "one two three" and stats["finish_reason"] == "stop"


def test_thinking_off(make, tok, expect_error):
    seen = []

    def script(prompt):
        seen.append(prompt)
        return tok.encode("Plain answer.")

    api, _ = make(script)
    stats, _ = run(api, {**chat(("user", "hi")), "thinking": {"type": "disabled"}})
    assert seen[-1][-2:] == [tok.token_to_id("<think>"), tok.token_to_id("</think>")]
    assert stats["reasoning_content"] is None and stats["content"] == "Plain answer."
    with expect_error(srv.RequestError, "thinking must be"):
        run(api, {**chat(("user", "hi")), "thinking": "maybe"})


def test_context_full(make, expect_error):
    api, _ = make(".</think>" + " word" * 400, max_seq=128)
    stats, _ = run(api, chat(("user", "hi")))
    assert stats["finish_reason"] == "length"
    with expect_error(srv.RequestError, "this server holds") as e:
        run(api, chat(("user", "long " * 200)))
    assert e.value.err_type == "context_length_exceeded"


def test_one_token_step(make):
    api, dec = make("x</think>y z", verify=False)
    stats, _ = run(api, chat(("user", "q")))
    assert stats["content"] == "y z" and dec.steps >= stats["completion_tokens"] - 1


@pytest.mark.parametrize("body", [{}, {"messages": []}, {"messages": [{"role": "robot", "content": "x"}]}])
def test_bad_requests(make, body, expect_error):
    api, _ = make("x")
    with expect_error(srv.RequestError, "messages") as e:
        run(api, body)
    assert e.value.status == 400


def _http(make, reply):
    api, dec = make(reply)
    httpd = srv.start_http(api, "127.0.0.1", 0)
    return httpd, httpd.server_address[1], dec


def _post(port, path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    return c.getresponse()


def test_http_stream_and_endpoints(make):
    httpd, port, _ = _http(make, "Think.</think>Streamed reply.")
    try:
        r = _post(port, "/v1/chat/completions", {**chat(("user", "hi")), "stream": True, "user": "alice"})
        assert r.status == 200 and r.getheader("X-Request-Id").startswith("chatcmpl-")
        events = [line[6:] for line in r.read().decode().split("\n\n") if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        chunks = [json.loads(e) for e in events[:-1]]
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        assert (reasoning, content) == ("Think.", "Streamed reply.")
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and chunks[-1]["usage"]["completion_tokens"] > 0

        r = _post(port, "/v1/completions", {"prompt": "hi"})
        body = json.loads(r.read())
        assert body["object"] == "text_completion" and body["choices"][0]["text"] == "Streamed reply."

        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        for path in ("/health", "/v1/models", "/models", "/v1/sessions"):
            c.request("GET", path)
            assert c.getresponse().status == 200 or pytest.fail(path)
            c.close()
        c.request("GET", "/v1/sessions")
        rows = json.loads(c.getresponse().read())["data"]
        assert any(row["id"] == "alice" for row in rows) and any(row["resident"] for row in rows)
        c.close()
        c.request("DELETE", "/v1/sessions/alice")
        assert json.loads(c.getresponse().read())["deleted"]
        c.close()

        r = _post(port, "/v1/chat/completions", {"messages": "nope"})
        assert r.status == 400 and json.loads(r.read())["error"]["type"] == "invalid_request_error"
        r = _post(port, "/v1/chat/completions/chatcmpl-x/cancel", {})
        assert r.status == 404
    finally:
        httpd.shutdown()


def test_cancel_stops_the_turn(make, tok):
    gate = threading.Event()

    def script(prompt):
        gate.wait(10)  # the turn's first token waits until the cancel is in
        return tok.encode(".</think>" + " more" * 300)

    api, dec = make(script)
    out = {}
    t = threading.Thread(target=lambda: out.update(run(api, chat(("user", "go")))[0]))
    t.start()
    while not api.engine.turns():
        pass
    assert api.cancel_user("u") == 1
    gate.set()
    t.join(10)
    assert out["finish_reason"] == "stop" and out["completion_tokens"] < 300
