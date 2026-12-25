# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host tests of the served chat template and parsers (no device, no server).

  * the served template renders every default prompt token for token as the stock one, over many message shapes;
  * its thinking-off switch works only from the request, and the parser returns such a reply in message.content;
  * a streamed reply adds up to the complete reply, however it is cut into deltas.
"""
import glob
import itertools
import os
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "serve"))
import hostonly  # noqa: E402, F401  no real ttnn in this process
SNAP = sorted(glob.glob(os.environ["HF_HOME"] + "/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*"))[0]

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}},
    },
}
BASH = {"type": "function", "function": {"name": "bash", "description": "Run a command", "parameters": {}}}
NAMESPACE = {"type": "namespace", "name": "fs", "description": "files", "tools": [TOOL, BASH], "defer_loading": True}
CALL = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo", "days": 2}}}


def user(x):
    return {"role": "user", "content": x}


MESSAGES = {
    "user": [user("hi")],
    "parts": [user([{"type": "text", "text": "a"}, {"type": "text", "text": "b <|eot|>"}])],
    "system": [{"role": "system", "content": "Be brief."}, user("hi")],
    "developer": [{"role": "developer", "content": "Reasoning effort matters."}, user("hi")],
    "own strength": [{"role": "system", "content": "Reasoning strength: 32."}, user("hi")],
    "multi-turn": [user("a"), {"role": "assistant", "content": "b"}, user("c")],
    "reasoning turn": [user("a"), {"role": "assistant", "content": "b", "reasoning": "why"}, user("c")],
    "reasoning_content": [user("a"), {"role": "assistant", "content": "b", "reasoning_content": "why"}, user("c")],
    "two users": [user("a"), user("b")],
    "tool turn": [
        user("weather?"),
        {"role": "assistant", "content": "Looking.", "reasoning": "r", "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "c1", "content": "rain"},
    ],
    "parallel calls": [
        user("weather?"),
        {"role": "assistant", "content": None, "tool_calls": [CALL, {**CALL, "id": "c2"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "rain"},
        {"role": "tool", "tool_call_id": "c2", "content": "sun"},
        {"role": "assistant", "content": "Rain, then sun."},
        user("thanks"),
    ],
    "unicode": [user("naïve 漢字 🙂\n\n\ttab")],
    "long": [user("word " * 5000)],
}
KWARGS = {
    "default": {},
    "tools": {"tools": [TOOL, BASH]},
    "namespace": {"tools": [NAMESPACE, BASH]},
    "effort": {"reasoning_effort": "low"},
    "effort None": {"reasoning_effort": None},
    "thinking on": {"enable_thinking": True},
    "thinking None": {"enable_thinking": None},
    "date": {"current_date": "2026-01-02"},
    "schema": {"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}},
    "no generation prompt": {"add_generation_prompt": False},
}


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(SNAP)


def templates():
    return Path(SNAP, "chat_template.jinja").read_text(), (ROOT / "serve/chat_template.jinja").read_text()


@pytest.mark.parametrize("kw", KWARGS)
@pytest.mark.parametrize("shape", MESSAGES)
def test_default_prompts_unchanged(tok, shape, kw):
    stock, served = templates()
    args = {"add_generation_prompt": True, "current_date": "2026-12-25", **KWARGS[kw]}
    a, b = (
        tok.apply_chat_template(MESSAGES[shape], chat_template=t, tokenize=True, return_dict=False, **args)
        for t in (stock, served)
    )
    assert len(a) > 10 and a == b


@pytest.mark.parametrize("off", [{"enable_thinking": False}, {"reasoning_effort": "none"}])
def test_thinking_off_changes_only_the_tail(tok, off):
    stock, served = templates()
    for shape, tools in itertools.product(MESSAGES, (None, [TOOL])):
        args = {"add_generation_prompt": True, "tokenize": False, "current_date": "x", "tools": tools}
        a = tok.apply_chat_template(MESSAGES[shape], chat_template=stock, **args)
        b = tok.apply_chat_template(MESSAGES[shape], chat_template=served, **args, **off)
        tail = " to=self<|message|><|eom|><|start|>assistant" if tools else " to=user<|message|>"
        assert b == a + tail


# ---- parsers
S, E, T, M = "<|start|>assistant", "<|eom|>", "<|eot|>", "<|message|>"
XML = (
    '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Oslo</atem:parameter>\n'
    '<atem:parameter name="days">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
)
CALLS = [("get_weather", '{"city": "Oslo", "days": 2}')]
# name: (model output, reasoning, content, tool calls)
REPLIES = {
    "answer": (f" to=self{M}Let me think.{E}{S} to=user{M}Paris < Rome.", "Let me think.", "Paris < Rome.", []),
    "no reasoning": (f" to=user{M}Paris.", None, "Paris.", []),
    "cut in reasoning": (f" to=self{M}Let me think", "Let me think", None, []),
    "call": (f" to=self{M}r{E}{S} to=get_weather{M}{XML}", "r", None, CALLS),
    "commentary, call": (
        f" to=self{M}r{E}{S} to=commentary{M}I'll look.{E}{S} to=get_weather{M}{XML}",
        "r",
        "I'll look.",
        CALLS,
    ),
    "two calls": (f" to=self{M}r{E}{S} to=get_weather{M}{XML}{E}{S} to=get_weather{M}{XML}", "r", None, CALLS * 2),
    "xml in reasoning": (f" to=self{M}use {XML} maybe{E}{S} to=user{M}ok", f"use {XML} maybe", "ok", []),
    "commentary, answer": (
        f" to=self{M}r{E}{S} to=commentary{M}Hm. {E}{S} to=user{M}Done.",
        "r",
        "Hm. Done.",
        [],
    ),
}


def make(tok, chat_template_kwargs=None, tools=None):
    import muse_parsers  # noqa: F401  registers muse_served

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.parser_manager import ParserManager

    cls = ParserManager.get_parser(
        tool_parser_name="muse_served", reasoning_parser_name="muse_served", enable_auto_tools=True, model_name="m"
    )
    req = ChatCompletionRequest(
        model="m", messages=[user("x")], tools=tools, chat_template_kwargs=chat_template_kwargs, stream=True
    )
    parser = cls(tok, req.tools, chat_template_kwargs=chat_template_kwargs or {})
    return parser, parser.adjust_request(req)


def prompt_ids(tok, **kw):
    text = tok.apply_chat_template(
        [user("x")], chat_template=templates()[1], add_generation_prompt=True, tokenize=False, **kw
    )
    return tok.encode(text, add_special_tokens=False)


def stream(tok, text, cut, prompt, **kw):
    parser, req = make(tok, **kw)
    ids = tok.encode(text, add_special_tokens=False)
    pieces, i = [], 0
    while i < len(ids):
        n = cut()
        pieces.append(ids[i : i + n])
        i += n
    done, sent, out = [], "", dict(reasoning="", content="", calls=[])
    for j, p in enumerate(pieces):
        done += p
        now = tok.decode(done)
        d = parser.parse_delta(now[len(sent) :], p, req, prompt_token_ids=prompt, finished=j == len(pieces) - 1)
        sent = now
        if d is None:
            continue
        out["reasoning"] += d.reasoning or ""
        out["content"] += d.content or ""
        out["calls"] += [(c.function.name, c.function.arguments) for c in d.tool_calls or []]
    return out["reasoning"] or None, out["content"] or None, out["calls"]


@pytest.mark.parametrize("name", REPLIES)
def test_reply_split(tok, name):
    text, reasoning, content, calls = REPLIES[name]
    tools = [TOOL] if calls else None
    parser, req = make(tok, tools=tools)
    r, c, t = parser.parse(text, req, enable_auto_tools=True)
    assert (r, c, [(x.name, x.arguments) for x in t or []]) == (reasoning, content, calls)
    rng, prompt = random.Random(0), prompt_ids(tok, tools=tools)
    cuts = [lambda: 1, lambda: 10**6] + [lambda k=k: rng.randint(1, k) for k in (2, 5, 20) for _ in range(5)]
    for cut in cuts:
        assert stream(tok, text, cut, prompt, tools=tools) == (reasoning, content, calls)


def test_thinking_off_reply_is_content(tok):
    kw = {"enable_thinking": False}
    text = "The quick brown fox: a < b, to=you."
    parser, req = make(tok, chat_template_kwargs=kw)
    assert parser.parse(text, req, enable_auto_tools=True)[:2] == (None, text)
    prompt, rng = prompt_ids(tok, **kw), random.Random(1)
    for cut in [lambda: 1, lambda: 10**6, lambda: rng.randint(1, 4)]:
        assert stream(tok, text, cut, prompt, chat_template_kwargs=kw) == (None, text, [])


def test_streaming_cost_is_linear(tok):
    import time

    prompt = prompt_ids(tok)
    took = []
    for n in (2000, 16000):
        t0 = time.perf_counter()
        r, _, _ = stream_ids(tok, n, prompt)
        took.append((time.perf_counter() - t0) / n)
        assert r.count("word") >= n - 10
    assert took[1] < 3 * took[0] + 50e-6, took


def stream_ids(tok, n, prompt):
    parser, req = make(tok)
    head = f" to=self{M}"
    out = ""
    for j in range(n):
        d = parser.parse_delta(head if j == 0 else " word", [1], req, prompt_token_ids=prompt, finished=j == n - 1)
        out += (d.reasoning or "") if d else ""
    return out, None, None


def test_reasoning_tokens_are_counted(tok):
    parser, _ = make(tok)
    ids = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    body = "Let me think, twice."
    for tail in ("", E, f"{E}{S} to=user{M}Paris."):
        assert parser.count_reasoning_tokens(ids(f" to=self{M}{body}{tail}")) == len(ids(body))
    assert parser.count_reasoning_tokens(ids(f" to=user{M}{body}")) == 0
    p, reply = prompt_ids(tok), ids(f" to=self{M}{body}{E}{S} to=user{M}Paris.")
    parser, req = make(tok)
    for i, t in enumerate(reply):
        parser.parse_delta(tok.decode([t]), [t], req, prompt_token_ids=p, finished=False)
        n = parser.count_reasoning_tokens(tuple(reply[: i + 1]))
    assert n == len(ids(body))
