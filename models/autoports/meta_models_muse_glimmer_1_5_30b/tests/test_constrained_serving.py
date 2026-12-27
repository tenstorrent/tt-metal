# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Structured output and forced tool calls through the whole vLLM server, over the stand-in model (no board).

    serve/host_tests.sh tests/test_constrained_serving.py      a few minutes; ports from $MUSE_TEST_PORT (default 8021)

The stand-in writes reasoning and an answer of random words, never JSON or a tool call: whatever fits a constraint here
was made by the grammar. It runs with speculation on and off; each request with thinking on and off, streaming and not.
"""

import itertools
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PORT = int(os.environ.get("MUSE_TEST_PORT", 8021))
FRAMING = re.compile(r"<\|[a-z_]+\|>|</?atem:|\bto=(?:self|user|commentary|get_|set_)")


@pytest.fixture(scope="module", params=[1, 0], ids=["speculation on", "speculation off"])
def server(request, tmp_path_factory):
    port = str(PORT + request.param)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env |= dict(RUN=str(tmp_path_factory.mktemp("serve")), SPECULATE=str(request.param), CONTEXT="8192")
    env |= dict(MUSE_KV_POOL_TOKENS="65536", HEALTH_S="300", MODEL="muse", MUSE_STANDIN_WORDS="12")
    subprocess.run([ROOT / "serve/launch.sh", "--standin", "--port", port], env=env, check=True, timeout=330)
    yield f"http://127.0.0.1:{port}"
    subprocess.run([ROOT / "serve/stop.sh", "--port", port], env=env, check=True, timeout=330)


def post(url, body):
    head = {"Content-Type": "application/json"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), head), timeout=120) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def chat(server, thinking=True, stream=False, **fields):
    """-> reasoning, content, [(tool, arguments)], finish reason; how a stream is put together is the client's part"""
    body = dict(model="muse", messages=[{"role": "user", "content": "hi"}], max_tokens=600, temperature=1.0, seed=3)
    body |= dict(stream=stream, chat_template_kwargs={"enable_thinking": thinking}) | fields
    status, text = post(server + "/v1/chat/completions", body)
    assert status == 200, text
    if not stream:
        choice = json.loads(text)["choices"][0]
        m = choice["message"]
        calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
        return m["reasoning"], m["content"] or None, calls, choice["finish_reason"]
    out, calls, finish = {"reasoning": "", "content": ""}, {}, None
    for line in text.splitlines():
        if not line.startswith("data: {"):
            continue
        for c in json.loads(line[6:])["choices"]:
            finish = c["finish_reason"] or finish
            for k in out:
                out[k] += c["delta"].get(k) or ""
            for t in c["delta"].get("tool_calls") or []:
                name, arguments = calls.get(t["index"], ("", ""))
                calls[t["index"]] = name + (t["function"].get("name") or ""), arguments + t["function"]["arguments"]
    return out["reasoning"] or None, out["content"] or None, [calls[i] for i in sorted(calls)], finish


def at_once(run, *jobs):
    with ThreadPoolExecutor(14) as pool:
        return list(pool.map(run, *jobs))


def is_ab(text):
    got = json.loads(text)
    assert set(got) == {"a", "b"} and type(got["a"]) is bool and got["b"] in ("x", "y"), got


SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "boolean"}, "b": {"enum": ["x", "y"]}},
    "required": ["a", "b"],
    "additionalProperties": False,
}


def matches(pattern):
    return lambda text: re.fullmatch(pattern, text) or pytest.fail(f"{text!r} is not {pattern}")


def schema(s):
    return {"type": "json_schema", "json_schema": {"name": "x", "schema": s}}


CONSTRAINTS = {
    "json_schema": (dict(response_format=schema(SCHEMA)), is_ab),
    "structured_outputs.json": (dict(structured_outputs={"json": SCHEMA}), is_ab),
    "regex": (dict(structured_outputs={"regex": "[0-9]{5}"}), matches("[0-9]{5}")),
    "choice": (dict(structured_outputs={"choice": ["yes", "no"]}), matches("yes|no")),
    "grammar": (dict(structured_outputs={"grammar": 'root ::= "ab" [0-9] "c"'}), matches("ab[0-9]c")),
}
BOTH = list(itertools.product([True, False], repeat=2))
MODES = pytest.mark.parametrize("thinking,stream", BOTH, ids=lambda x: "yes" if x else "no")


@MODES
@pytest.mark.parametrize("name", CONSTRAINTS)
def test_the_answer_meets_the_constraint(server, name, thinking, stream):
    fields, check = CONSTRAINTS[name]
    for reasoning, content, calls, finish in at_once(
        lambda seed: chat(server, thinking, stream, seed=seed, **fields), range(4)
    ):
        assert finish == "stop" and not calls
        check(content)
        assert bool(reasoning) == thinking, reasoning
        assert not FRAMING.search((reasoning or "") + content)


@MODES
def test_json_object(server, thinking, stream):
    # The stand-in has no reason to close a string, so the object may be cut; it is one from the first character on.
    reasoning, content, _, finish = chat(
        server, thinking, stream, response_format={"type": "json_object"}, max_tokens=200
    )
    assert bool(reasoning) == thinking and re.match(r'\{\s*("|\}$)', content), content
    assert finish == "length" or type(json.loads(content)) is dict


@pytest.mark.parametrize("thinking", [True, False])
def test_hidden_reasoning(server, thinking):
    reasoning, content, _, _ = chat(server, thinking, response_format=schema(SCHEMA), include_reasoning=False)
    assert reasoning is None
    is_ab(content)


def tool(name, **properties):
    parameters = {"type": "object", "properties": properties, "required": list(properties)[:2]}
    return {"type": "function", "function": {"name": name, "description": name, "parameters": parameters}}


CITY = {"type": "string", "enum": ["Oslo", "Rome", "12"]}
TOOLS = [
    tool("get_weather", city=CITY, wind={"type": "boolean"}, units={"enum": ["C", "F"]}),
    tool("set_alarm", on={"type": "boolean"}, place={"$ref": "#/$defs/city"}),
]
TOOLS[1]["function"]["parameters"]["$defs"] = {"city": CITY}


def check_calls(calls, names=("get_weather", "set_alarm")):
    assert calls
    for name, arguments in calls:
        got = json.loads(arguments)
        assert name in names
        if name == "get_weather":
            assert got["city"] in CITY["enum"] and type(got["wind"]) is bool and got.get("units", "C") in ("C", "F")
        else:
            assert got["place"] in CITY["enum"] and type(got["on"]) is bool


def towards(server, name):
    """The stand-in has no wish for a tool: between the recipients that the grammar leaves it picks at random, and it does
    not know how to end a commentary. This makes it lean to one tool, once the grammar has it write a recipient."""
    body = dict(model="muse", prompt=f" to={name}", add_special_tokens=False)
    return {"logit_bias": {json.loads(post(server + "/tokenize", body)[1])["tokens"][1]: 12}}


def forced(server, thinking, stream, name, least=6, **fields):
    """The complete ones of eight replies. All keep to the grammar; one that strayed as told above is cut."""
    fields = dict(tools=TOOLS, max_tokens=250) | towards(server, name) | fields
    done = []
    for r in at_once(lambda seed: chat(server, thinking, stream, seed=seed, **fields), range(8)):
        reasoning, content, calls, finish = r
        assert bool(reasoning) == thinking and not FRAMING.search((reasoning or "") + (content or ""))
        if finish != "length":
            check_calls(calls)
            done.append(r)
    assert len(done) >= least
    return done


@MODES
def test_required_tool(server, thinking, stream):
    names = set()
    for name in ("get_weather", "set_alarm"):
        for _, _, calls, finish in forced(server, thinking, stream, name, 3, tool_choice="required"):
            assert finish == "tool_calls"
            names |= {n for n, _ in calls}
    assert names == {"get_weather", "set_alarm"}


@MODES
def test_named_tool(server, thinking, stream):
    for name in ("get_weather", "set_alarm"):
        choice = {"type": "function", "function": {"name": name}}
        for _, _, calls, finish in forced(server, thinking, stream, name, tool_choice=choice):
            assert finish == "stop" and [n for n, _ in calls] == [name]


def test_one_call_when_asked(server):
    fields = dict(tool_choice="required", parallel_tool_calls=False)
    assert all(len(calls) == 1 for _, _, calls, _ in forced(server, True, False, "get_weather", **fields))


@MODES
def test_tools_and_a_schema(server, thinking, stream):
    """tool_choice auto beside a response_format: a tool call or a formatted answer, nothing else."""
    _, content, calls, _ = chat(server, thinking, stream, tools=TOOLS, response_format=schema(SCHEMA))
    if calls:
        check_calls(calls)
    else:
        is_ab(content)


@pytest.mark.parametrize("stream", [False, True])
def test_completions(server, stream):
    """A raw completion has no reasoning: the constraint holds from its first token on."""

    def run(name, prompt):
        fields, check = CONSTRAINTS[name]
        body = dict(model="muse", prompt=prompt, max_tokens=1500, temperature=1.0, seed=5, stream=stream) | fields
        status, text = post(server + "/v1/completions", body)
        assert status == 200, text
        events = (
            [json.loads(x[6:]) for x in text.splitlines() if x.startswith("data: {")] if stream else [json.loads(text)]
        )
        choices = [c for e in events for c in e["choices"]]
        if (
            choices[-1]["finish_reason"] != "stop"
        ):  # vLLM's own grammar allows white space without end between JSON tokens
            assert "json" in name and re.match(r"\s*\{\s*(\"|$)", "".join(c["text"] for c in choices))
        else:
            check("".join(c["text"] for c in choices))

    prompts = "Once upon a time", "<|start|>assistant to=self<|message|>", "<|start|>assistant"
    at_once(run, *zip(*itertools.product(CONSTRAINTS, prompts)))


def test_a_stream_is_the_complete_reply(server):
    """One kind at a time: beside a row that the host samples, a seeded row draws other tokens than alone."""
    required = dict(tools=TOOLS, tool_choice="required", max_tokens=250) | towards(server, "set_alarm")
    for fields in ({}, CONSTRAINTS["json_schema"][0], CONSTRAINTS["regex"][0], required, dict(tools=TOOLS)):
        jobs = [(seed, thinking) for seed in range(3) for thinking in (True, False)]
        full = at_once(lambda job: chat(server, job[1], seed=job[0], **fields), jobs)
        assert at_once(lambda job: chat(server, job[1], True, seed=job[0], **fields), jobs) == full


def test_many_at_once(server):
    """Constrained rows of every kind beside free ones in one batch."""
    jobs = [(i, CONSTRAINTS[list(CONSTRAINTS)[i % 6]] if i % 6 < 5 else ({}, None)) for i in range(28)]

    def run(job):
        i, (fields, check) = job
        reasoning, content, calls, finish = chat(server, thinking=i % 2 == 0, stream=i % 3 == 0, seed=i, **fields)
        assert finish == "stop" and content and not calls and not FRAMING.search((reasoning or "") + content)
        if check:
            check(content)
        else:
            assert re.fullmatch(r"[\w ]+", content), content

    at_once(run, jobs)


def test_refusals(server):
    """What cannot be enforced is a clear 400."""
    user = [{"role": "user", "content": "hi"}]
    odd = tool("get_weather", **{'a"b': {"type": "string"}})
    status, text = post(
        server + "/v1/chat/completions", dict(model="muse", messages=user, tools=[odd], tool_choice="required")
    )
    assert status == 400 and "cannot be enforced" in text, text
    flat = [{"type": "function", **t["function"]} for t in TOOLS]
    status, text = post(server + "/v1/responses", dict(model="muse", input="hi", tools=flat, tool_choice="required"))
    assert status == 400 and "cannot be enforced" in text, text
    # vLLM would send this schema to its guidance backend, but one engine works with one backend: xgrammar here
    odd = {"type": "array", "items": {"type": "integer"}, "uniqueItems": True}
    for bad in ({"regex": "[0-9"}, {"json": odd}):
        for stream in (False, True):
            body = dict(model="muse", messages=user, structured_outputs=bad, stream=stream)
            status, text = post(server + "/v1/chat/completions", body)
            assert status == 400, text


@pytest.mark.parametrize("effort", ["none", "low"])
def test_responses(server, effort):
    fmt = {"format": {"type": "json_schema", "name": "x", "schema": SCHEMA}}
    body = dict(model="muse", input="hi", text=fmt, max_output_tokens=600, reasoning={"effort": effort})
    status, text = post(server + "/v1/responses", body)
    assert status == 200, text
    parts = [c["text"] for item in json.loads(text)["output"] if item["type"] == "message" for c in item["content"]]
    is_ab("".join(parts))
