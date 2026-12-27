# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One property over many replies (host, no server): the complete reply and a stream of it, however its tokens are cut into
deltas, give the same reasoning, content and tool calls, and no framing reaches the client but what the answer quotes.
"""

import itertools
import random
import re

import pytest
from test_chat_serving import CALLS, TOOL, XML, E, M, S, T, templates, user
from test_chat_serving import tok  # noqa: F401  the fixture

R = f" to=self{M}think{E}{S}"
CALL = f" to=get_weather{M}"
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
TOOLS = {"tools": [TOOL]}
NONE = {"tools": [TOOL], "tool_choice": "none"}
NAMED = {"tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}
TWO = XML.replace("</atem:function_calls>", "") + XML.replace("<atem:function_calls>\n", "")
QUOTES = f"Write {XML} to call it: <atem:invoke starts it, </atem:invoke> ends it."

# name: (the model's text, request fields, reasoning, content, calls)
CASES = {
    "answer": (R + f" to=user{M}Paris < Rome.\n\nto be", {}, "think", "Paris < Rome.\n\nto be", []),
    "answer, stop token in the text": (R + f" to=user{M}Paris{T}", {}, "think", "Paris", []),
    "no reasoning": (f" to=user{M}Paris", {}, None, "Paris", []),
    "empty reasoning": (f" to=self{M}{E}{S} to=user{M}Hi", {}, None, "Hi", []),
    "nothing": ("", {}, None, None, []),
    "nothing after reasoning": (f" to=self{M}think{E}", {}, "think", None, []),
    "nothing in the answer": (R + f" to=user{M}{T}", {}, "think", None, []),
    "no header": ("Paris, to=you.", {}, None, "Paris, to=you.", []),
    "header without a recipient": (R + f"{M}Paris", {}, "think", "Paris", []),
    "several reasoning blocks": (
        f" to=self{M}a{E}{S} to=self{M}{E}{S} to=self{M}b{E}{S} to=user{M}ok",
        {},
        "a\nb",
        "ok",
        [],
    ),
    "two answers": (R + f" to=user{M}one{E}{S} to=user{M} two", {}, "think", "one two", []),
    "commentary, answer": (R + f" to=commentary{M}Hm. {E}{S} to=user{M}Done", {}, "think", "Hm. Done", []),
    "another role": (R + f" to=user{M}Hi{E}<|start|>user{M}And?{T}{S} to=user{M}!", {}, "think", "Hi!", []),
    "header glued on": (f" to=self{M}Look it up. to=user{M}ok", {}, "Look it up.", "ok", []),
    "header glued on, call": (f" to=self{M}Look it up.{CALL}{XML}", TOOLS, "Look it up.", None, CALLS),
    "stray markers": (R + f" to=user{M}a{M}b<|start|>", {}, "think", "ab", []),
    "white space": (R + f" to=user{M}\n\n", {}, "think", "\n\n", []),
    # cut by max_tokens
    "cut in reasoning at <": (f" to=self{M}if a <", {}, "if a <", None, []),
    "cut in reasoning at to": (f" to=self{M}I want to", {}, "I want to", None, []),
    "cut in reasoning at to=": (f" to=self{M}I set to=", {}, "I set to=", None, []),
    "cut in answer at <": (R + f" to=user{M}if a <", {}, "think", "if a <", []),
    "cut in answer at to": (R + f" to=user{M}I want to", {}, "think", "I want to", []),
    "cut in the first header": (" to=self", {}, None, None, []),
    "cut in a header": (R + " to=get_we", TOOLS, "think", None, []),
    "cut before a call's body": (R + CALL, TOOLS, "think", None, []),
    "cut in a call": (R + CALL + XML[:90], TOOLS, "think", None, []),
    "cut in a call after commentary": (
        R + f" to=commentary{M}I'll look.{E}{S}{CALL}{XML[:90]}",
        TOOLS,
        "think",
        "I'll look.",
        [],
    ),
    "cut in the second call": (R + f"{CALL}{XML}{E}{S}{CALL}{XML[:90]}", TOOLS, "think", None, CALLS),
    "cut in a call, named": (R + CALL + XML[:90], NAMED, "think", None, []),
    # tool calls
    "call": (R + CALL + XML + T, TOOLS, "think", None, CALLS),
    "call, named": (R + CALL + XML + T, NAMED, "think", None, CALLS),
    "call, thinking off": (f"{CALL}{XML}", TOOLS | OFF, None, None, CALLS),
    "commentary, call": (R + f" to=commentary{M}I'll look.{E}{S}{CALL}{XML}", TOOLS, "think", "I'll look.", CALLS),
    "white space, call": (R + f" to=commentary{M}\n{E}{S}{CALL}{XML}", TOOLS, "think", None, CALLS),
    "two calls": (R + f"{CALL}{XML}{E}{S}{CALL}{XML}", TOOLS, "think", None, CALLS * 2),
    "two calls in one message": (R + CALL + TWO, TOOLS, "think", None, CALLS * 2),
    "call, reasoning, call": (R + f"{CALL}{XML}{E}{S}{R}{CALL}{XML}", TOOLS, "think\nthink", None, CALLS * 2),
    "call, answer": (R + f"{CALL}{XML}{E}{S} to=user{M}Done.", TOOLS, "think", "Done.", CALLS),
    "call without a header": (XML, TOOLS, None, None, CALLS),
    "unknown tool": (
        R + f" to=nosuch{M}" + XML.replace("get_weather", "nosuch"),
        TOOLS,
        "think",
        None,
        [("nosuch", CALLS[0][1])],
    ),
    # malformed calls
    "call never closed": (R + CALL + XML.replace("</atem:invoke>", "") + E, TOOLS, "think", None, []),
    "call without a name": (R + CALL + XML.replace(' name="get_weather"', ""), TOOLS, "think", None, []),
    "json in a call": (R + CALL + '{"city": "Oslo"}' + E, TOOLS, "think", None, []),
    "json in a call, then an answer": (R + CALL + f'{{"city": 1}}{E}{S} to=user{M}Hm', TOOLS, "think", "Hm", []),
    # calls nobody asked for
    "call, no tools": (R + CALL + XML, {}, "think", None, []),
    "call, tool_choice none": (R + f" to=commentary{M}I'll look.{E}{S}{CALL}{XML}{E}", NONE, "think", "I'll look.", []),
    "call and answer, tool_choice none": (R + f"{CALL}{XML}{E}{S} to=user{M}Done.", NONE, "think", "Done.", []),
    "answer, tool_choice none": (R + f" to=user{M}Hi", NONE, "think", "Hi", []),
    # quotes of the tags
    "quoted in the answer": (R + f" to=user{M}{QUOTES}{T}", {}, "think", QUOTES, []),
    "quoted in the answer, tools": (R + f" to=user{M}{QUOTES}{T}", TOOLS, "think", QUOTES, []),
    "quoted, tool_choice none": (R + f" to=user{M}{QUOTES}{T}", NONE, "think", QUOTES, []),
    "quoted in reasoning": (f" to=self{M}{QUOTES}{E}{S} to=user{M}ok", TOOLS, QUOTES, "ok", []),
    "quoted, then a call": (f" to=self{M}{QUOTES}{E}{S}{CALL}{XML}", TOOLS, QUOTES, None, CALLS),
    "quoted, thinking off": (QUOTES, OFF, None, QUOTES, []),
    # thinking off
    "off": ("Hi there, a <b> to you", OFF, None, "Hi there, a <b> to you", []),
    "off, own header": (f" to=user{M}Hi", OFF, None, "Hi", []),
    "off, begins like a header": (" to=5 is even", OFF, None, " to=5 is even", []),
    "off, two answers": (f"one{E}{S} to=user{M} two", OFF, None, "one two", []),
    "off, tools": (f" to=user{M}Hi", TOOLS | OFF, None, "Hi", []),
    "off, tools, none": (f" to=user{M}Hi", NONE | OFF, None, "Hi", []),
    "off, tools, no header": ("Hi", NONE | OFF, None, "Hi", []),
}


def make(tok, fields):
    import muse_parsers  # noqa: F401  registers muse_served

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.parser_manager import ParserManager

    cls = ParserManager.get_parser(
        tool_parser_name="muse_served", reasoning_parser_name="muse_served", enable_auto_tools=True
    )
    request = ChatCompletionRequest(model="m", messages=[user("x")], **fields)
    parser = cls(tok, request.tools, chat_template_kwargs=request.chat_template_kwargs or {}, model_config=None)
    request.skip_special_tokens = False  # adjust_request, without the grammar of a named tool, which changes no text
    return parser, request


def complete(tok, text, fields):
    parser, request = make(tok, fields)
    reasoning, content, calls = parser.parse(text, request, enable_auto_tools=True)
    return reasoning, content, [(c.name, c.arguments) for c in calls or []]


def streamed(tok, texts, cuts, fields, prompt):
    """texts[i]: the text of the first i tokens; cuts: where the deltas end"""
    parser, request = make(tok, fields)
    reasoning, content, calls, a = "", "", [], 0
    for b in cuts:
        ids = [1] * (b - a)
        d = parser.parse_delta(texts[b][len(texts[a]) :], ids, request, prompt_token_ids=prompt, finished=b == cuts[-1])
        a = b
        if d is not None:
            reasoning, content = reasoning + (d.reasoning or ""), content + (d.content or "")
            assert [c.index for c in d.tool_calls] == list(range(len(calls), len(calls) + len(d.tool_calls)))
            calls += [(c.function.name, c.function.arguments) for c in d.tool_calls]
    return reasoning or None, content or None, calls


def splits(n, rng):
    """Where the deltas of an n-token reply end: every way if there are few, else every size, every pair, and random ones."""
    if n <= 9:
        for k in range(n):
            yield from ([*c, n] for c in itertools.combinations(range(1, n), k))
        return
    yield from ([*range(k, n, k), n] for k in (*range(1, 9), n))
    yield from ([k, n] for k in range(1, n))
    for k in (2, 5, 20) * 5:
        yield [*itertools.takewhile(lambda x: x < n, itertools.accumulate(rng.randint(1, k) for _ in range(n))), n]


@pytest.mark.parametrize("name", CASES)
def test_streams_and_complete_replies_agree(tok, name):
    text, fields, *expected = CASES[name]
    expected = tuple(expected)
    assert complete(tok, text, fields) == expected
    ids = tok.encode(text, add_special_tokens=False)
    texts = [tok.decode(ids[:i]) for i in range(len(ids) + 1)]
    kw = {k: v for k, v in (fields.get("chat_template_kwargs") or {}).items()} | (
        {"tools": [TOOL]} if "tools" in fields else {}
    )
    prompt = tok.apply_chat_template(
        [user("x")], chat_template=templates()[1], add_generation_prompt=True, tokenize=False, **kw
    )
    prompt = tok.encode(prompt, add_special_tokens=False)
    rng = random.Random(name)
    for cuts in splits(len(ids), rng) if ids else [[0]]:
        assert streamed(tok, texts, cuts, fields, prompt) == expected, cuts

    # The same for the reply cut after any of its tokens, where nothing but quotes may look like framing.
    quotes = any(k in name for k in ("quote", "glued", "own header"))
    for n in range(1, len(ids)):
        got = complete(tok, texts[n], fields)
        for k in (1, 3, rng.randint(2, 12)):
            assert streamed(tok, texts, [*range(k, n, k), n], fields, prompt) == got, (n, k)
        shown = (got[0] or "") + (got[1] or "")
        assert quotes or not re.search(r"<\||atem|to=(?!you|5|$)", shown), shown


def test_a_grammar_keeps_the_schemas_types(tok):
    """Digits written for a string stay a string where the call was made under the tool's schema."""
    parser, request = make(tok, NAMED)
    parser.adjust_request(request)
    text = R + CALL + XML.replace("Oslo", "12")
    assert parser.parse(text, request, enable_auto_tools=True)[2][0].arguments == '{"city": "12", "days": 2}'


def test_the_end_of_reasoning_from_token_ids(tok):
    """What the engine asks when a grammar covers the answer alone (/v1/responses, /v1/completions)."""
    from vllm.reasoning import ReasoningParserManager

    import muse_parsers  # noqa: F401

    cls = ReasoningParserManager.get_reasoning_parser("muse_served")
    chat, raw = cls(tokenizer=tok, chat_template_kwargs={}), cls(tokenizer=tok)
    ids = lambda text: tok.encode(text, add_special_tokens=False)  # noqa: E731
    head = f"<|start|>user{M}Say to=user{T}{S}"
    for text, ended in {
        head: False,
        head + f" to=user{M}": True,
        head + f" to=user{M}{{": True,
        head + f" to=self{M}": False,
        head + f" to=self{M}{E}{S}": False,
        f"<|start|>user{M}Hi": False,
        f"<|start|>user{M}to=user": False,
    }.items():
        assert chat.is_reasoning_end(ids(text)) == ended, text
        assert raw.is_reasoning_end(ids(text))
    before = ids(f" to=self{M}say to=user{E}{S} to=commentary{M}hm{E}{S} to=user")
    reply, prompt = before + ids(f'{M}{{"a": 1}}'), ids(head)
    for a, b in itertools.combinations(range(len(reply) + 1), 2):  # tokens a..b arrive in one step
        assert chat.is_reasoning_end_streaming(prompt + reply[:b], reply[a:b]) == (a <= len(before) < b), (a, b)
