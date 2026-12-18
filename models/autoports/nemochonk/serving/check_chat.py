# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned Mistral tokenizer and grammar factory on CPU, without engine startup."""

import os
import sys
import tempfile

from .launch import BASE, DEFAULT_PATH


def check():
    # No plugin entry points or device API imports for this host-side compatibility probe.
    os.environ.update(VLLM_PLUGINS="", PYTHONDONTWRITEBYTECODE="1", VLLM_NO_USAGE_STATS="1")
    sys.modules["ttnn"] = None
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.mistral import MistralParser
    from vllm.tokenizers.mistral import MistralTokenizer

    from .chat import install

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
    install()
    install()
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
