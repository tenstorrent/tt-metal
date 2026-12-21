# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""calc-gsm8k example: calculator, tool schema and rewards. Needs the Qwen3 tokenizer, no device."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import pytest
from transformers import AutoTokenizer
from transformers.utils import get_json_schema
from ttml.trainers.grpo_trainer.tool_calling import Qwen3ToolCallParser, ToolCall, run_tool_calls

_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "sources", "examples", "grpo", "calc_gsm8k")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_DIR, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


calc = _load("calc_gsm8k_utils")


@pytest.mark.parametrize(
    "expression, result",
    [("(56 - 23) * 2", "66"), ("5/13*260", "100"), ("1/3", "0.333333"), ("-4.5 + 1", "-3.5"), ("7", "7")],
)
def test_calculator(expression, result):
    assert calc.calculator(expression) == result


@pytest.mark.parametrize("expression", ["2**3", "1/0", "abs(-1)", "x + 1", "1 +", "1" * 201])
def test_calculator_errors(expression):
    assert calc.calculator(expression).startswith("Error:")


SFT_DATA_TOOLS = (
    '[{"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression and '
    'return the result.", "parameters": {"type": "object", "properties": {"expression": {"type": "string", '
    '"description": "The arithmetic expression to evaluate. Only numbers, + - * / and parentheses are allowed, e.g. '
    '\\"(56 - 23) * 2\\"."}}, "required": ["expression"]}, "return": {"type": "string"}}}]'
)


def test_calculator_tool_schema_equals_the_sft_data():
    assert [get_json_schema(calc.calculator)] == json.loads(SFT_DATA_TOOLS)


def test_calculator_tool_without_expression_is_an_invalid_call():
    tools = {"calculator": calc.calculator}
    assert run_tool_calls([ToolCall("calculator", {})], tools, 2048)[0].startswith("Error: invalid tool call")
    assert run_tool_calls([ToolCall("calculator", {"expression": "6*7"})], tools, 2048) == ["42"]


def test_float_gold():
    assert calc.float_gold(1600.0) == "1600"
    assert calc.float_gold(3244047.0999999996) == "3244047.1"
    assert calc.float_gold(-0.5) == "-0.5"


def test_completions_writer_creates_the_output_dir(tmp_path):
    writer = _load("calc_gsm8k_grpo").CompletionsWriter(str(tmp_path / "run"))
    assert not (tmp_path / "run").exists()
    writer.on_train_begin(None)
    writer.on_step_end(SimpleNamespace(metrics={}), 1)
    assert (tmp_path / "run" / "completions.jsonl").exists()


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")


def _tool_call(expression):
    body = json.dumps({"name": "calculator", "arguments": {"expression": expression}})
    return f"<tool_call>\n{body}\n</tool_call>"


def _call(expression, think="step"):
    return f"<think>\n{think}\n</think>\n\n{_tool_call(expression)}<|im_end|>"


def _decoded_rollout(tokenizer, turns, results):
    """The reward input: all turns and tool responses, decoded as score_rollout does."""
    parser = Qwen3ToolCallParser(tokenizer)
    text = "".join(turn + parser.tool_response_text([r]) for turn, r in zip(turns, results)) + turns[-1]
    return tokenizer.decode(tokenizer.encode(text, add_special_tokens=False), skip_special_tokens=True)


FINAL = "<think>\nSo she has 72 apples.\n</think>\n\n<answer>72</answer><|im_end|>"


@pytest.mark.parametrize(
    "turns, results, gold, correct, tool_use, no_answer, repeated",
    [
        pytest.param(
            [_call("7*8"), _call("56+16"), FINAL], ["56", "72"], 72.0, 1.0, 0.1, 0.0, 0.0, id="two calls, right"
        ),
        pytest.param(
            [_call("7*8"), _call("56+16"), FINAL], ["56", "72"], 71.0, 0.0, 0.1, 0.0, 0.0, id="two calls, wrong"
        ),
        pytest.param([_call("7*"), FINAL], ["Error: could not evaluate"], 72.0, 1.0, 0.0, 0.0, 0.0, id="failed call"),
        pytest.param(
            [_call("7*8"), "<think>\n56 + 16 = 72\n</think>\n\n<answer>72</answer><|im_end|>"],
            ["56"],
            72.0,
            1.0,
            0.0,
            0.0,
            0.0,
            id="inline step",
        ),
        pytest.param([FINAL], [], 72.0, 1.0, 0.0, 0.0, 0.0, id="no call"),
        pytest.param(
            [_call("7*8"), _call("7 * 8"), FINAL], ["56", "56"], 72.0, 1.0, 0.1, 0.0, -0.05, id="repeated call"
        ),
        pytest.param(
            [_call("7*8"), _call("7*8")], ["56"], 72.0, 0.0, 0.1, -0.3, 0.0, id="no answer, unanswered repeat"
        ),
        pytest.param(
            [_call("7*8", think=_tool_call("7*8")), FINAL], ["56"], 72.0, 1.0, 0.1, 0.0, 0.0, id="call in think"
        ),
    ],
)
def test_rewards(tokenizer, turns, results, gold, correct, tool_use, no_answer, repeated):
    text = _decoded_rollout(tokenizer, turns, results)
    assert "<tool_call>" in text or not results
    assert calc.correctness_reward([text], answer=[gold]) == [correct]
    assert calc.tool_use_reward([text]) == [tool_use]
    assert calc.no_answer_penalty([text]) == [no_answer]
    assert calc.repeated_call_penalty([text]) == [repeated]


def test_tool_call_stats(tokenizer):
    rollouts = [
        _decoded_rollout(tokenizer, [_call("7*8"), _call("7*"), FINAL], ["56", "Error: could not evaluate"]),
        _decoded_rollout(tokenizer, [_call("7*8"), _call("56+16")], ["56"]),
        _decoded_rollout(tokenizer, [FINAL], []),
    ]
    assert calc.tool_call_stats(rollouts) == {
        "tool_calls_per_rollout": 1.0,
        "failed_tool_calls_per_rollout": 1 / 3,
        "rollouts_with_tool_call": 2 / 3,
        "rollouts_with_answer": 2 / 3,
    }
