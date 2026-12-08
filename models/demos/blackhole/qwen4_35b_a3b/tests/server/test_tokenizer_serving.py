# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer, chat template and parsers of the server, on a prepared model dir, on CPU (serving venv only).

The model dir holds REAL copies (no blob symlinks) of the checkpoint's small files: config.json, generation_config.json,
tokenizer_config.json, tiktoken.model, tokenization_qwen4.py, encoding_qwen4.py and tokenizer-compat/.  It is built by
serving/INSTALL_PLAN.md step "model dir" and found through QWEN4_SERVING_MODEL_DIR; the tests skip when it is absent.

What the server relies on (all of it checked here, nothing needs a chip):
  * the remote-code Qwen4Tokenizer reproduces the checkpoint README's token ids;
  * vLLM 0.34 renders chat requests with ``tokenizer.apply_chat_template(tokenize=True)``, so the Python encoder's exact
    ids reach the model, but vLLM insists on SOME chat template (``--chat-template``); the Qwen4 tokenizer ignores the text;
  * the ``qwen3`` reasoning parser and the ``qwen3_coder`` tool parser read what the Qwen4 encoder writes.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
pytest.importorskip("tiktoken")
transformers = pytest.importorskip("transformers")

MODEL_DIR = Path(os.environ.get("QWEN4_SERVING_MODEL_DIR", "/home/ttuser/ssinghal/serving/model_dir"))
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "tiktoken.model").is_file(), reason=f"no model dir at {MODEL_DIR}")

IM_START, IM_END, THINK_O, THINK_C = 248045, 248046, 248068, 248069
README_USER = "Write a Python function to merge two sorted linked lists. <think>"
README_IDS = [  # checkpoint README-tokenizer.md, reasoning_effort="high", preserve_thinking=True
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198,
    7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198,
    248045, 74455, 198, 248068,
]  # fmt: skip
README_COMPAT_IDS = README_IDS[:27] + [220, 13314, 741, 29] + README_IDS[30:]  # "<think>" in user text as plain text
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "zip": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
ASSISTANT = {
    "role": "assistant",
    "reasoning_content": "I should call the tool.",
    "content": "Let me check.",
    "tool_calls": [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3, "zip": "75001"}},
        }
    ],
}


@pytest.fixture(scope="module")
def tok():
    return transformers.AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)


@pytest.fixture(scope="module")
def encoder_module(tok):
    mod = sys.modules[type(tok).__module__]
    return sys.modules[mod.Qwen4ChatEncoder.__module__]


@pytest.fixture(scope="module")
def vllm_tok():
    from vllm.tokenizers import get_tokenizer

    return get_tokenizer(str(MODEL_DIR), trust_remote_code=True)


@pytest.fixture(scope="module")
def model_config():
    """What safe_apply_chat_template reads from the ModelConfig on this path."""
    return SimpleNamespace(
        tokenizer_revision=None,
        code_revision=None,
        tokenizer=str(MODEL_DIR),
        model=str(MODEL_DIR),
        trust_remote_code=True,
        hf_config=SimpleNamespace(model_type="qwen4_moe"),
    )


@pytest.fixture(scope="module")
def jinja():
    return (MODEL_DIR / "tokenizer-compat" / "chat_template.jinja").read_text()


def chat_ids(tok, messages, **kw):
    kw.setdefault("add_generation_prompt", True)
    return tok.apply_chat_template(messages, tokenize=True, **kw)


def test_model_dir_is_real_files():
    links = [str(p) for p in MODEL_DIR.rglob("*") if p.is_symlink()]
    assert links == []  # no blob symlinks: the dir can be copied or mounted anywhere
    assert not list(MODEL_DIR.glob("*.safetensors"))  # the weights come from QWEN4_WEIGHTS_ROOT, not from here


def test_vocabulary_matches_the_model_config_and_stop_tokens(tok):
    config = json.loads((MODEL_DIR / "config.json").read_text())
    gen = json.loads((MODEL_DIR / "generation_config.json").read_text())
    assert tok.vocab_size == config["text_config"]["vocab_size"] == 248320
    assert tok.eos_token_id == IM_END and tok.eos_token_id in gen["eos_token_id"]  # vLLM stops on both ids
    assert set(gen["eos_token_id"]) == {IM_END, 248044}
    assert (gen["temperature"], gen["top_k"], gen["top_p"]) == (1.0, 20, 0.95)  # the launch overrides temperature to 0


def test_readme_example_ids_are_reproduced(tok):
    got = chat_ids(tok, [{"role": "user", "content": README_USER}], tools=[], reasoning_effort="high")
    assert got == README_IDS
    assert tok.decode(got[-1]) == "<think>"  # the generation prompt opens the thinking block


def test_compat_tokenizer_differs_only_on_control_lookalikes(jinja):
    compat = transformers.AutoTokenizer.from_pretrained(str(MODEL_DIR / "tokenizer-compat"))
    got = compat.apply_chat_template(
        [{"role": "user", "content": README_USER}],
        tools=[],
        add_generation_prompt=True,
        tokenize=True,
        sanitize_control_tokens=True,
        return_dict=True,
        reasoning_effort="high",
        preserve_thinking=True,
    )["input_ids"]
    assert (
        got == README_COMPAT_IDS
    )  # the fallback is NOT token-identical; this is why the Qwen4 tokenizer is the default


def test_vllm_renders_chat_requests_with_the_exact_ids(vllm_tok, model_config, jinja, tok):
    from vllm.renderers.hf import safe_apply_chat_template

    conv = [{"role": "user", "content": README_USER}]
    got = safe_apply_chat_template(
        model_config, vllm_tok, conv, tools=None, chat_template=jinja, tokenize=True, add_generation_prompt=True
    )
    assert isinstance(got, list)
    assert got == chat_ids(tok, conv)  # `<think>` typed by the user stays plain text (not the control token)
    assert got.count(THINK_O) == 1  # only the generation prompt's own
    rendered = safe_apply_chat_template(
        model_config, vllm_tok, conv, tools=None, chat_template=jinja, tokenize=False, add_generation_prompt=True
    )
    assert vllm_tok.encode(rendered, add_special_tokens=False).count(THINK_O) == 2  # the string path would inject one


def test_vllm_needs_a_chat_template_argument(vllm_tok, model_config, expect_error):
    from vllm.renderers.hf import ChatTemplateResolutionError, safe_apply_chat_template

    with expect_error(ChatTemplateResolutionError, "must provide a chat template"):
        safe_apply_chat_template(
            model_config, vllm_tok, [{"role": "user", "content": "hi"}], tools=None, chat_template=None
        )


@pytest.mark.parametrize("kw", [dict(reasoning_effort="off"), dict(enable_thinking=False)])
def test_thinking_off_prefills_the_empty_think_block(vllm_tok, model_config, jinja, tok, kw):
    from vllm.renderers.hf import safe_apply_chat_template

    conv = [{"role": "user", "content": "hi"}]
    got = safe_apply_chat_template(
        model_config, vllm_tok, conv, tools=None, chat_template=jinja, tokenize=True, add_generation_prompt=True, **kw
    )
    assert got[-2:] == [THINK_O, THINK_C]
    assert chat_ids(tok, conv)[-1:] == [THINK_O]  # default is thinking on


def test_tools_are_rendered_into_the_system_turn(tok):
    ids = chat_ids(tok, [{"role": "user", "content": "weather in Paris?"}], tools=TOOLS)
    text = tok.decode(ids)
    assert text.count("\n<tools>\n") == 1 and '"name": "get_weather"' in text
    assert text.startswith("<|im_start|>system\n") and text.endswith("<|im_start|>assistant\n<think>")
    assert (
        tok.apply_chat_template([{"role": "user", "content": "weather in Paris?"}], tools=TOOLS, tokenize=False) == text
    )


def test_reasoning_and_tool_parsers_read_the_encoders_assistant_turn(tok, vllm_tok, encoder_module):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    user = {"role": "user", "content": "weather in Paris?"}
    ids = chat_ids(tok, [user, ASSISTANT], tools=TOOLS, add_generation_prompt=False, preserve_thinking=True)
    header = [IM_START, 74455, 198]  # "<|im_start|>assistant\n"
    start = max(i for i in range(len(ids) - 2) if ids[i : i + 3] == header) + 3
    body = ids[start:]  # <think> ... </think> content <tool_call>...</tool_call> <|im_end|> \n
    assert body[0] == THINK_O  # the prompt's own think prefill
    generated = body[1 : body.index(IM_END)]  # what the model would emit after a `<think>` generation prompt

    ref = encoder_module.parse_assistant_response_ids(body, tok)
    assert ref["reasoning_content"] == "I should call the tool." and ref["content"] == "Let me check."
    assert [c["name"] for c in ref["tool_calls"]] == ["get_weather"]

    request = ChatCompletionRequest(model="m", messages=[user], tools=TOOLS)
    reasoning_parser = ReasoningParserManager.get_reasoning_parser("qwen3")(vllm_tok)
    reasoning, content = reasoning_parser.extract_reasoning(vllm_tok.decode(generated), request)
    assert reasoning == ref["reasoning_content"]
    result = ToolParserManager.get_tool_parser("qwen3_coder")(vllm_tok).extract_tool_calls(content, request)
    assert result.tools_called and result.content == ref["content"]
    (call,) = result.tool_calls
    assert call.function.name == "get_weather"
    # the request's tool schema types the values: "75001" stays a string, days becomes an integer
    assert json.loads(call.function.arguments) == {"city": "Paris", "days": 3, "zip": "75001"}
    assert ref["tool_calls"][0]["arguments"]["zip"] == 75001  # the encoder's schema-less parser loses that
