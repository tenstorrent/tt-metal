# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``demo/server.py`` without a device: its engine, reply parsing and HTTP surface over a scripted stand-in for
:class:`GLM53TracedDecoder` (the same step API: ``submit``, ``poll``, ``flush``), with the checkpoint's tokenizer and chat template.

Run::

    pytest models/experimental/glm53/tests/test_server.py
"""

from __future__ import annotations

import http.client
import json
import threading
from collections import deque
from types import SimpleNamespace

import pytest

from models.experimental.glm53.demo import server as srv
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, SNAPSHOT
from models.experimental.glm53.tt.sampling import CHECKPOINT_DEFAULT, GREEDY

pytestmark = CHECKPOINT_SKIP


def StepResult(tokens, drafts):  # model.StepResult, whose module needs ttnn
    return SimpleNamespace(tokens=tokens, drafts=drafts)


class FakeDecoder:
    """Replies to a prompt with ``script(prompt)`` (ids), then the first stop token forever. Like the device, it knows
    only what its steps carry: ``rows[slot]`` is a slot's cache, and a step's outputs follow from the rows below it.
    With ``verify`` a step takes two tokens, and its draft for the next is right every other time."""

    def __init__(self, script, stop: int, max_seq: int = 1024, verify: bool = True, slots: int = 1):
        self.script, self.stop, self.slots = script, stop, slots
        self.per_step = 2 if verify else 1
        self.max_pos = max_seq - 2 * self.per_step
        self.rows: list[list[int]] = [[] for _ in range(slots)]
        self.prompts: list[list[int]] = []  # every turn's (Engine.submit's), to know where a reply starts
        self.inflight = deque()
        self.log: list[dict] = []  # every submit
        self.max_outstanding = self.flushed = 0
        self.before_poll = lambda: None

    def _next(self, seq: list[int]) -> int:
        """The model: the token after ``seq``."""
        prompt = max((p for p in self.prompts if seq[: len(p)] == p), key=len, default=None)
        if prompt is None:  # inside a prompt: a guess nothing may use
            return self.stop
        reply, k = self.script(prompt), len(seq) - len(prompt)
        return reply[k] if k < len(reply) else self.stop

    def submit(self, tokens, pos, *, forced=0, following=None, slot=0, sampling=None) -> None:
        rows = self.rows[slot]
        assert 0 <= forced < len(tokens) <= self.per_step and pos <= len(rows), "a step above rows never written"
        assert pos + self.per_step <= self.max_pos
        rows[pos:] = tokens
        self.log.append(dict(tokens=tokens, pos=pos, forced=forced, following=following, slot=slot, sampling=sampling))
        got = []
        for r in range(len(tokens)):
            got.append(self._next(rows[: pos + r + 1]))
            if r + 1 < len(tokens) and r >= forced and tokens[r + 1] != got[-1]:
                break
        del rows[pos + len(got) :]  # a rejected draft's row
        drafts = []
        if self.per_step > 1:
            right = self._next(rows + got[-1:])
            drafts = [right if len(self.log) % 2 else right + 1]
        self.inflight.append(StepResult(got[forced:], drafts))
        self.max_outstanding = max(self.max_outstanding, len(self.inflight))

    def poll(self):
        self.before_poll()
        return self.inflight.popleft()

    def flush(self, posted: int) -> None:
        self.inflight.clear()
        self.flushed += posted

    @property
    def steps(self) -> int:
        """Reply steps."""
        return sum(not self._prompt_step(s) for s in self.log)

    def _prompt_step(self, s: dict) -> bool:
        return any(
            s["pos"] + len(s["tokens"]) <= len(p) and p[s["pos"] :][: len(s["tokens"])] == s["tokens"]
            for p in self.prompts
        )


@pytest.fixture(scope="module")
def tok():
    from models.experimental.glm53.tt.tokenizer_chat import load_tokenizer

    return load_tokenizer(SNAPSHOT)


@pytest.fixture
def make(tok):
    """``make(reply_text_or_fn, **engine)`` -> (api, fake decoder), the engine running on a thread."""
    started = []

    def build(
        reply,
        ahead: int = 4,
        max_seq: int = 1024,
        verify: bool = True,
        max_new: int | None = 256,
        slots: int = 1,
        link=None,
        sampling=GREEDY,
    ):
        fn = reply if callable(reply) else (lambda prompt: tok.encode(reply))
        dec = FakeDecoder(fn, tok.stop_token_ids[1], max_seq, verify, slots)  # <|user|> ends a turn
        engine = srv.Engine(dec, link, 8, ahead)
        submit = engine.submit
        engine.submit = lambda turn: (dec.prompts.append(turn.prompt), submit(turn))
        api = srv.GenerationServer(tok, engine, "glm-5.3", max_new, None, sampling=sampling)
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
    assert dec.max_outstanding == 4  # the prompt's steps; a reply's go one at a time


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
    # another conversation, with one slot, restarts after the shared template header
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
    with expect_error(srv.RequestError, "a conversation holds") as e:
        run(api, chat(("user", "long " * 200)))
    assert e.value.err_type == "context_length_exceeded"


def test_reply_fills_the_context_without_a_cap(make):
    api, dec = make(".</think>" + " word" * 2000, max_seq=512, max_new=None)
    assert api.model_record()["max_output_tokens"] == dec.max_pos
    stats, _ = run(api, chat(("user", "hi")))
    used = stats["prompt_tokens"] + stats["completion_tokens"]
    assert stats["finish_reason"] == "length" and dec.max_pos - 8 <= used <= dec.max_pos
    stats, _ = run(api, {**chat(("user", "hi")), "max_tokens": 7})
    assert stats["completion_tokens"] == 7


def test_max_new_tokens_flag(monkeypatch, expect_error):
    monkeypatch.delenv("GLM53_SERVE_MAX_TOKENS", raising=False)
    assert srv.parse_args([]).max_new_tokens is None
    assert srv.parse_args(["--max-new-tokens", "9"]).max_new_tokens == 9
    monkeypatch.setenv("GLM53_SERVE_MAX_TOKENS", "12")
    assert srv.parse_args([]).max_new_tokens == 12
    with expect_error(SystemExit, "2"):  # argparse exits with status 2
        srv.parse_args(["--max-new-tokens", "0"])


@pytest.mark.parametrize("verify", [True, False])
def test_ignore_eos(make, verify):
    api, _ = make("a</think>b", verify=verify)  # then stop tokens for ever
    body = {**chat(("user", "hi")), "max_tokens": 20}
    stats, _ = run(api, body)
    assert stats["finish_reason"] == "stop" and stats["completion_tokens"] < 20
    stats, deltas = run(api, {**body, "ignore_eos": True})
    assert stats["finish_reason"] == "length" and stats["completion_tokens"] == 20
    assert stats["content"] == "b" and "".join(c for _, c in deltas) == "b"


def test_tool_choice(make, tok, expect_error):
    seen = []

    def script(prompt):
        seen.append(tok.decode(prompt, skip_special_tokens=False))
        return tok.encode("a</think>b")

    api, _ = make(script)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    body = {**chat(("user", "hi")), "tools": tools}
    for choice, offered in ((None, True), ("auto", True), ("none", False)):
        run(api, {**body, "tool_choice": choice})
        assert ("get_weather" in seen[-1]) == offered, choice
    for choice in ("required", {"type": "function", "function": {"name": "get_weather"}}):
        with expect_error(srv.RequestError, "tool_choice") as e:
            run(api, {**body, "tool_choice": choice})
        assert e.value.status == 400


def _metrics(port) -> dict[str, float]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/metrics")
    r = c.getresponse()
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/plain")
    lines = [line for line in r.read().decode().splitlines() if not line.startswith("#")]
    return {name: float(value) for name, value in (line.rsplit(" ", 1) for line in lines)}


def test_metrics(make):
    httpd, port, dec = _http(make, "Think.</think>Some reply of several tokens.")
    try:
        before = _metrics(port)
        assert before["glm53_turns_running"] == before['glm53_turns_total{outcome="stop"}'] == 0
        usage = []
        for extra in ({}, {"max_tokens": 3}):
            r = _post(port, "/v1/chat/completions", {**chat(("user", "hi")), **extra})
            usage.append(json.loads(r.read())["usage"])
        # refused before the stream starts, so with a status
        for bad in ({"ignore_eos": "yes"}, {"tool_choice": "required"}, {"n": 2}, {"max_tokens": 0}):
            r = _post(port, "/v1/chat/completions", {**chat(("user", "hi")), "stream": True, **bad})
            assert r.status == 400, bad
        m = _metrics(port)
        assert m['glm53_turns_total{outcome="stop"}'] == m['glm53_turns_total{outcome="length"}'] == 1
        assert m["glm53_completion_tokens_total"] == sum(u["completion_tokens"] for u in usage)
        assert m["glm53_prompt_tokens_cached_total"] == sum(u["prompt_cache_hit_tokens"] for u in usage) > 0
        assert m["glm53_prompt_tokens_fed_total"] == sum(u["prompt_cache_miss_tokens"] for u in usage)
        assert m["glm53_decode_steps_total"] == m["glm53_draft_tokens_total"] == dec.steps > 0
        assert 0 < m["glm53_draft_tokens_accepted_total"] <= dec.steps
        assert m['glm53_http_errors_total{code="400"}'] == 4
        assert m["glm53_time_to_first_token_seconds_count"] == 2
        assert m['glm53_time_to_first_token_seconds_bucket{le="+Inf"}'] == 2
        assert m["glm53_turns_running"] == m["glm53_turns_queued"] == 0
    finally:
        httpd.shutdown()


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
    api, dec = make(".</think>" + " more" * 300)
    dec.before_poll = lambda: len(dec.inflight) == 1 and gate.wait(10)  # the prompt fed, wait until the cancel is in
    out = {}
    t = threading.Thread(target=lambda: out.update(run(api, chat(("user", "go")))[0]))
    t.start()
    while not api.engine.turns():
        pass
    assert api.cancel_user("u") == 1
    gate.set()
    t.join(10)
    assert out["finish_reason"] == "stop" and out["completion_tokens"] < 300
    assert 'glm53_turns_total{outcome="cancelled"} 1' in api.metrics_text()


def _say(api, history, text, user="u", **body):
    """The next turn of the conversation ``history`` (extended in place) -> its stats."""
    history.append({"role": "user", "content": text})
    stats, _ = run(api, {"messages": history, **body}, user=user)
    history.append({"role": "assistant", "content": stats["content"], "reasoning_content": stats["reasoning_content"]})
    return stats


@pytest.mark.parametrize("verify", [True, False])
def test_conversations_keep_their_slots(make, tok, verify):
    """Alternating conversations feed only their new messages, and reply as they do alone."""

    def script(prompt):
        return tok.encode(f"Hm {sum(prompt) % 997}.</think>Reply {sum(prompt) % 9973} to {len(prompt)} tokens.")

    system = {"role": "system", "content": "You are a careful assistant. " * 8}
    alone = {}
    for user in "ab":
        api, _ = make(script, verify=verify)
        h = [system]
        alone[user] = [_say(api, h, f"{user} asks {i}", user)["content"] for i in range(3)]
    api, dec = make(script, verify=verify, slots=2)
    hist = {u: [system] for u in "ab"}
    for i in range(3):
        for user in "ab":
            before = len(tok.encode_chat(hist[user])) if i else 0
            stats = _say(api, hist[user], f"{user} asks {i}", user)
            assert stats["content"] == alone[user][i]
            # all but the last reply's end, which the template closes
            assert stats["cached_tokens"] >= before - 3 if i else stats["cached_tokens"] == 0
    assert {s["slot"] for s in dec.log} == {0, 1}
    rows = api.slot_rows()
    assert [r["user"] for r in rows] == ["a", "b"] and all(r["tokens"] > 0 for r in rows)
    assert all(r["resident"] for r in api.session_rows())

    # a third takes the slot unused longest, and a freed slot goes first
    _say(api, [system], "c asks", "c")
    assert [r["user"] for r in api.slot_rows()] == ["c", "b"]
    api.reset_user("b")
    _say(api, [system], "d asks", "d")
    assert [r["user"] for r in api.slot_rows()] == ["c", "d"]


def test_follow_up_without_the_reasoning(make, tok):
    """A client that does not send the reasoning back still continues its conversation: up to its last prompt."""
    api, _ = make("Long thoughts here.</think>Hello.", slots=2)
    first = chat(("user", "Hi"))
    run(api, first)
    stats, _ = run(api, chat(("user", "Hi"), ("assistant", "Hello."), ("user", "Again")))
    assert stats["cached_tokens"] >= len(tok.encode_chat(first["messages"])) - 1
    assert [r["tokens"] > 0 for r in api.slot_rows()] == [True, False]


def test_cancel_during_the_prompt(make):
    api, dec = make(".</think>ok", max_seq=4096, slots=2)
    body = chat(("user", "word " * 2000))
    polls = []

    def before_poll():
        polls.append(len(dec.inflight))
        if len(polls) == 10:
            api.cancel_user("u")

    dec.before_poll = before_poll
    stats, _ = run(api, body)
    assert stats["cancelled"] and stats["finish_reason"] == "stop" and stats["completion_tokens"] == 0
    assert len(polls) == len(dec.log) <= 10 + 4 and not dec.inflight
    # the same prompt again goes on from there
    dec.before_poll = lambda: None
    stats, _ = run(api, body)
    assert stats["cached_tokens"] == 2 * len(polls) and stats["content"] == "ok"


@pytest.mark.parametrize("reply", ["x</think>y", ".</think>" + " word" * 100])
def test_other_ranks_post_every_step(make, reply):
    """The followers' posted steps stay ahead of the submitted ones, and the shutdown uses up what is left."""
    link = SimpleNamespace(posted=0, cmds=[])

    def send(cmd):
        link.cmds.append(cmd)
        link.posted += cmd.get("n", 0)

    link.send = send
    api, dec = make(reply, link=link)
    dec.before_poll = lambda: None
    submit = dec.submit

    def checked(*a, **kw):
        assert link.posted > len(dec.log)
        submit(*a, **kw)

    dec.submit = checked
    for i in range(3):
        run(api, chat(("user", f"hi {i}")))
        assert 0 <= link.posted - len(dec.log) <= 8
    api.engine.close()
    assert link.cmds[-1] == {"op": "exit"} and link.posted == len(dec.log) + dec.flushed


def test_stop_ends_the_running_reply(make):
    api, dec = make(".</think>" + " word" * 5000, max_seq=8192, max_new=None)
    dec.before_poll = lambda: len(dec.log) > 40 and api.engine.stop()
    stats, _ = run(api, chat(("user", "hi")))
    assert stats["cancelled"] and stats["completion_tokens"] < 100


def test_sampling_requests(make, expect_error):
    api, dec = make("a</think>b c d", sampling=CHECKPOINT_DEFAULT)

    def sampling_of(**body):
        dec.log.clear()
        run(api, {**chat(("user", "a question of some length")), **body}, user=str(body))
        replies = [s["sampling"] for s in dec.log if not (s["forced"] or s["following"] is not None)]
        # the prompt's own steps draw nothing, but for the last
        assert all(s["sampling"] is None for s in dec.log if s["following"] is not None)
        assert replies and all(s == replies[0] for s in replies)
        return replies[0]

    default = sampling_of()
    assert (default.temperature, default.top_p, default.top_k) == (1.0, 0.95, None) and default.seed is not None
    assert sampling_of().seed != default.seed
    p = sampling_of(temperature=0.5, top_p=0.8, top_k=20, seed=7)
    assert (p.temperature, p.top_p, p.top_k, p.seed) == (0.5, 0.8, 20, 7)
    assert sampling_of(top_k=-1).top_k is None
    for greedy in ({"temperature": 0}, {"top_k": 1}):
        assert sampling_of(**greedy).is_greedy
    for bad in (
        {"temperature": -1},
        {"temperature": 3},
        {"temperature": "hot"},
        {"temperature": True},
        {"temperature": float("nan")},
        {"top_p": 0},
        {"top_p": 1.5},
        {"top_k": 2.5},
        {"top_k": -2},
        {"seed": "x"},
    ):
        with expect_error(srv.RequestError, next(iter(bad))) as e:
            run(api, {**chat(("user", "hi")), **bad})
        assert e.value.status == 400
    api.sampling = None  # served with --greedy
    assert sampling_of(temperature=1.0).is_greedy


def test_sampling_flags(monkeypatch, expect_error):
    for name in ("SLOTS", "TEMPERATURE", "TOP_P", "GREEDY", "PROMPT_AHEAD"):
        monkeypatch.delenv(f"GLM53_SERVE_{name}", raising=False)
    s = srv.parse_args([]).sampling
    assert (s.temperature, s.top_p) == (1.0, 0.95)
    assert srv.parse_args(["--temperature", "0"]).sampling.is_greedy
    assert srv.parse_args(["--greedy"]).sampling is None
    for bad in (["--temperature", "9"], ["--slots", "0"], ["--prompt-ahead", "-1"]):
        with expect_error(SystemExit, "2"):  # argparse exits with status 2
            srv.parse_args(bad)
