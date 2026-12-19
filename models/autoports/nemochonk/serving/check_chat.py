# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned Mistral tokenizer and grammar factory on CPU, without engine startup."""

import os
import sys
import tempfile

from .launch import BASE, DEFAULT_PATH


def check_bytes(tokenizer):
    from vllm.tokenizers.detokenizer_utils import detokenize_incrementally

    v = tokenizer.get_vocab()
    # Real splits in SWE100, plus byte-by-byte four-byte text and a tool argument.
    for ids, expected in [
        ([1073, 4445, 1136, 1074, 4445, 1169, 1074], "I∈J∩J"),
        ([184893, 1138, 17015, 1182], " ⋊⁶"),
        ([tokenizer.tokenizer.num_special_tokens + b for b in "𐐀".encode()], "𐐀"),
    ]:
        for skip in (False, True):
            for left, right in [("[THINK]", "[/THINK]"), ("[TOOL_CALLS]", "[ARGS]")]:
                sequence = [v[left], *ids, v[right], 1074]
                assert tokenizer.decode(sequence, skip_special_tokens=False) == left + expected + right + "J"
                previous = None
                prefix = read = 0
                text = ""
                for end in range(1, len(sequence) + 1):
                    new, delta, prefix, read = detokenize_incrementally(
                        tokenizer, sequence[:end], previous, prefix, read, skip_special_tokens=skip
                    )
                    previous = (previous or []) + new
                    text += delta
                    assert (left + expected + right + "J").startswith(text), (sequence, skip, text)
                assert text == left + expected + right + "J"


def check_parser_cache(tokenizer):
    from copy import copy

    from vllm.parser.engine import streaming_parser_engine as engine
    from vllm.parser.mistral import MistralParser, mistral_config

    from .chat import install

    build = engine._build_drop_info
    config = mistral_config(reasoning_encoding="special_token")
    install(parser_cache=False)
    assert engine._build_drop_info is build

    def feed(parser, chunks):
        return [parser._engine.feed(text, ids) for text, ids in chunks] + [parser._engine.finish()]

    # Use both token IDs and split literal tokens. Mix plain and reasoning
    # streams through fresh parser objects, with a partial token in one lexer.
    baseline = MistralParser(tokenizer)
    drops = build(config, tokenizer)
    vocab = tokenizer.get_vocab()
    special = next(text for text in tokenizer.all_special_tokens if vocab.get(text) in drops.extra_token_ids)
    parts = [
        ("[THINK]", [vocab["[THINK]"]]),
        ("reasoning", []),
        ("[/THINK]", [vocab["[/THINK]"]]),
        (special, [vocab[special]]),
        ("response", []),
    ]
    plain = [("text", []), (special[:2], []), (special[2:], []), (" end", [])]
    reference = feed(baseline, parts)
    other = feed(MistralParser(tokenizer), plain)
    assert any(e.value == "reasoning" for events in reference for e in events)
    install()
    lookup = engine._build_drop_info
    install()
    assert lookup is engine._build_drop_info and lookup is not build
    first, second = MistralParser(tokenizer), MistralParser(tokenizer)
    assert first._engine._lexer is not second._engine._lexer
    assert first._engine._lexer._shape is second._engine._lexer._shape
    observed = [second._engine.feed(*part) for part in plain[:2]]
    assert feed(first, parts) == reference
    assert observed + feed(second, plain[2:]) == other
    assert lookup(config, tokenizer) is lookup(config, tokenizer)
    assert lookup(config, copy(tokenizer)) is not lookup(config, tokenizer)
    alternate = mistral_config(reasoning_encoding="text")
    assert lookup(alternate, tokenizer) is not lookup(alternate, tokenizer)


def check():
    # No plugin entry points or device API imports for this host-side compatibility probe.
    os.environ.update(VLLM_PLUGINS="", PYTHONDONTWRITEBYTECODE="1", VLLM_NO_USAGE_STATS="1")
    sys.modules["ttnn"] = None
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.mistral import MistralParser
    from vllm.tokenizers.mistral import MistralTokenizer

    tokenizer = MistralTokenizer.from_pretrained(str(DEFAULT_PATH))
    parser = MistralParser(tokenizer)
    messages = [dict(role="user", content="Report the working directory.")]
    function = dict(
        name="bash",
        description="Run a command",
        parameters=dict(type="object", properties=dict(command=dict(type="string")), required=["command"]),
    )
    auto = [dict(type="function", function=function)]
    strict = [dict(type="function", function=dict(**function, strict=True))]
    text = tokenizer.apply_chat_template(messages, reasoning_effort="max")
    tool = tokenizer.apply_chat_template(messages, tools=auto, reasoning_effort="max")
    native = {
        effort: tokenizer.apply_chat_template(messages, reasoning_effort=effort) for effort in ("low", "high", "max")
    }
    check_parser_cache(tokenizer)

    def rendered(effort=None, **opts):
        request = ChatCompletionRequest(messages=messages, reasoning_effort=effort, **opts)
        params = request.build_chat_params(None, "auto").with_defaults(
            {"reasoning_effort": "low", "enable_thinking": False}
        )
        return tokenizer.apply_chat_template(messages, **params.get_apply_chat_template_kwargs())

    assert rendered() == [*native["low"], 34, 35]
    assert rendered(add_generation_prompt=False) == native["low"]
    for effort, ids in native.items():
        assert rendered(effort) == ids
    assert rendered() == [*native["low"], 34, 35]
    check_bytes(tokenizer)
    assert text == tokenizer.apply_chat_template(messages, reasoning_effort="max")
    assert tool == tokenizer.apply_chat_template(messages, tools=auto, reasoning_effort="max")
    assert text != tool

    def adjust(**kwargs):
        req = ChatCompletionRequest(messages=messages, **kwargs)
        return parser.adjust_request(req)

    assert adjust().structured_outputs is None
    request = adjust(tools=auto, tool_choice="auto")
    assert request.structured_outputs is None and not request.skip_special_tokens
    pattern = "(abc)+"
    assert adjust(structured_outputs=dict(regex=pattern)).structured_outputs.regex == pattern
    grammar = 'start: "abc"'
    assert adjust(structured_outputs=dict(grammar=grammar)).structured_outputs.grammar == grammar
    for forced in [
        dict(tools=auto, tool_choice="required"),
        dict(tools=auto, tool_choice=dict(type="function", function=dict(name="bash"))),
        dict(tools=strict, tool_choice="auto"),
        dict(tools=auto, tool_choice="auto", parallel_tool_calls=False),
        dict(response_format=dict(type="json_object")),
        dict(
            response_format=dict(
                type="json_schema", json_schema=dict(name="command", strict=True, schema=function["parameters"])
            )
        ),
    ]:
        req = adjust(**forced)
        assert req.structured_outputs.grammar and req._grammar_from_parser
        assert parser.adjust_request(req).structured_outputs.grammar == req.structured_outputs.grammar
    print("Pinned tokenizer and explicit grammar checks passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=BASE) as scratch:
        os.environ.update(TMPDIR=scratch, VLLM_CACHE_ROOT=scratch, VLLM_CONFIG_ROOT=scratch, XDG_CACHE_HOME=scratch)
        check()
