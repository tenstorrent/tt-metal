# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The grammar that serve/muse_parsers.py makes of a request, on replies as the model writes them (host, no server):
which it takes to their end, and that the mask before each token allows it exactly when the grammar takes it."""

import pytest
import torch
from test_chat_serving import E, M, S, user
from test_chat_serving import tok  # noqa: F401  the fixture

EOT = 200008
THINK = f" to=self{M}hm to=you <x>{E}{S}"
SAID = f" to=commentary{M}Let me.{E}{S}"
PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "kid": {"$ref": "#/$defs/kid"},
    },
    "required": ["name"],
    "$defs": {"kid": {"type": "object", "properties": {"age": {"type": "integer"}}}},
}
SHORT = {"type": "object", "properties": {"n": {"type": "string", "maxLength": 3}}, "required": ["n"]}
BASH = {
    "command": {"type": "string"},
    "timeout": {"type": "integer"},
    "env": {"type": "object", "additionalProperties": {"type": "string"}},
    "cwd": {"type": ["string", "null"]},
    "who": {"$ref": "#/$defs/who"},
}


def tool(name, properties=None, **more):
    parameters = {} if properties is None else {"parameters": {"type": "object", "properties": properties, **more}}
    return {"type": "function", "function": {"name": name, **parameters}}


TOOLS = [
    tool("bash", BASH, required=["command"], **{"$defs": {"who": {"type": "string", "enum": ["me", "you"]}}}),
    tool("noargs", {}),
    tool("bare"),
    tool("open", {}, additionalProperties=True),
]


def call(name, **args):
    values = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in args.items())
    head = f'<atem:function_calls>\n<atem:invoke name="{name}">\n'
    return f" to={name}{M}{head}{values}</atem:invoke>\n</atem:function_calls>"


def schema(s):
    return {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": s}}}


def answer(text):
    return THINK + f" to=user{M}" + text


SHELL = call("bash", command="ls <a> | grep '</b>' <<EOF\n\"x\"\nEOF")
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
REQUIRED = {"tools": TOOLS, "tool_choice": "required"}
FORMAT = schema(PERSON) | {"tools": TOOLS}
NAMED = {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "bash"}}}
WHOLE, OPEN, NO = "whole", "open", "no"  # taken to its end; taken, not finished; refused at some token
CASES = [
    (schema(PERSON), answer('{"name": "a <b> & \\"q\\" é 漢 < | x", "tags": ["<", "|"], "kid": {"age": 3}}'), WHOLE),
    (schema(PERSON), answer('{\n    "name": "x"\n}'), WHOLE),
    (schema(PERSON), THINK + answer('{"name": "x"}'), WHOLE),
    (schema(PERSON), f' to=user{M}{{"name": "x"}}', WHOLE),
    (schema(PERSON), " to=self" + M + "hm", OPEN),
    (schema(PERSON), " to=self" + M + "hm<|eot|>", NO),
    (schema(PERSON), " to=self" + M + "hm<|end_of_text|>", NO),
    (schema(PERSON), answer('{"name": "x'), OPEN),
    (schema(PERSON), answer('{"name": "x' + E), NO),
    (schema(PERSON), answer('{"name": 3}'), NO),
    (schema(PERSON), answer("Sure"), NO),
    (schema(PERSON), THINK + SAID, NO),  # it would stand in the content
    (schema(PERSON), THINK + SHELL, NO),
    (schema(PERSON) | OFF, '{"name": "x"}', WHOLE),
    (schema(PERSON) | OFF, answer('{"name": "x"}'), NO),
    (schema(SHORT), answer('{"n": "abc"}'), WHOLE),
    (schema(SHORT), answer('{"n": "abcd"}'), NO),
    ({"response_format": {"type": "json_object"}}, answer('{"a": [1, {"b": null}]}'), WHOLE),
    ({"response_format": {"type": "json_object"}}, answer("[1]"), NO),
    (REQUIRED, THINK + SHELL, WHOLE),
    (REQUIRED, SHELL, WHOLE),
    (REQUIRED, THINK + SAID + SHELL, WHOLE),
    (REQUIRED, SHELL + E + S + call("noargs"), WHOLE),
    (REQUIRED, SHELL + E + S + THINK + call("noargs"), WHOLE),
    (REQUIRED, THINK + call("bash", command="ls", cwd="/x", timeout=5), WHOLE),  # the optional ones in any order
    (REQUIRED, THINK + call("bash", command="ls", who="me", env='{"A": "1"}'), WHOLE),
    (REQUIRED, THINK + call("bash", command="ls", who="us"), NO),
    (REQUIRED, THINK + call("bash", timeout=5), NO),
    (REQUIRED, THINK + call("bash", command="ls", timeout="x"), NO),
    (REQUIRED, THINK + call("bash", command="ls " + E), NO),
    (REQUIRED, THINK + call("noargs"), WHOLE),
    (REQUIRED, THINK + call("noargs", a=1), NO),
    (REQUIRED, THINK + call("bare"), WHOLE),
    (REQUIRED, THINK + call("open", anything="x"), WHOLE),
    (REQUIRED, THINK + call("nosuch"), NO),
    (REQUIRED, answer("Hi"), NO),
    (REQUIRED, SHELL + E + S + f" to=user{M}", NO),
    (REQUIRED | OFF, SAID + SHELL, WHOLE),
    (REQUIRED | OFF, THINK, NO),
    (REQUIRED | {"parallel_tool_calls": False}, SHELL + E, NO),
    (NAMED, THINK + SHELL, WHOLE),
    (NAMED, THINK + call("noargs"), NO),
    (NAMED, SHELL + E, NO),
    (FORMAT, THINK + SHELL, WHOLE),
    (FORMAT, answer('{"name": "x"}'), WHOLE),
    (FORMAT, answer("Hi"), NO),
]


@pytest.fixture(scope="module")
def grammar(tok):
    """request fields -> the compiled grammar, by vLLM's own way to it"""
    import json

    import muse_parsers  # noqa: F401
    import xgrammar as xgr

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.parser_manager import ParserManager
    from vllm.sampling_params import SamplingParams
    from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar

    cls = ParserManager.get_parser(
        tool_parser_name="muse_served", reasoning_parser_name="muse_served", enable_auto_tools=True
    )
    compiler, made = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok, vocab_size=202048), max_threads=2), {}

    def get(fields):
        key = json.dumps(fields)
        if key not in made:
            request = ChatCompletionRequest(model="m", messages=[user("x")], **fields)
            parser = cls(tok, request.tools, chat_template_kwargs=request.chat_template_kwargs or {})
            request = parser.adjust_request(request)
            constraint = request.extract_structured_outputs()
            validate_xgrammar_grammar(SamplingParams(structured_outputs=constraint))
            assert request.resolve_reasoning_ended(parser, [1]) is True  # the grammar holds from the first token on
            made[key] = compiler.compile_structural_tag(constraint.structural_tag)
        return xgr.GrammarMatcher(made[key], override_stop_tokens=[200001, EOT], max_rollback_tokens=15)

    return get


@pytest.mark.parametrize("fields,text,verdict", CASES)
def test_grammar(tok, grammar, fields, text, verdict):
    matcher, mask = grammar(fields), torch.zeros(1, (202048 + 31) // 32, dtype=torch.int32)
    for i, token in enumerate(ids := tok.encode(text, add_special_tokens=False)):
        matcher.fill_next_token_bitmask(mask, 0)
        allowed = bool(mask[0, token // 32].item() >> (token % 32) & 1)
        assert matcher.accept_token(token) == allowed
        if not allowed:
            assert verdict == NO, (tok.decode(ids[:i]), tok.decode([token]))
            return
    assert verdict == (WHOLE if matcher.accept_token(EOT) else OPEN)


def test_an_ordinary_request_has_no_grammar(tok):
    import muse_parsers

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    for fields in (
        {},
        {"tools": TOOLS},
        {"tools": TOOLS, "tool_choice": "none"},
        OFF,
        {"response_format": {"type": "text"}},
    ):
        request = ChatCompletionRequest(model="m", messages=[user("x")], **fields)
        request = muse_parsers.MuseServedReasoningParser(tok, chat_template_kwargs={}).adjust_request(request)
        assert request.extract_structured_outputs() is None and not request._grammar_from_parser
