# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Multi-turn tool calling on Qwen3-0.6B.

The tests up to the device section need only the tokenizer. The device tests need one Blackhole chip:
    cd tt-train/tests/python/remote_rollout
    python3 -m pytest -s test_ttt_multi_turn.py
"""

from __future__ import annotations

import ast
import operator
import types

import numpy as np
import pytest
from transformers import AutoTokenizer
from ttml.trainers.grpo_trainer.tool_calling import (
    Qwen3ToolCallParser,
    ToolCall,
    generate_tool_turns,
    run_tool_calls,
)

MODEL_ID = "Qwen/Qwen3-0.6B"
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculator(expression: str):
    """
    Evaluate one arithmetic expression with + - * /.

    Args:
        expression: For example 17*23
    """

    def evaluate(node):
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"unsupported expression {expression!r}")

    value = evaluate(ast.parse(expression, mode="eval").body)
    return str(int(value)) if float(value).is_integer() else str(value)


@pytest.fixture(scope="module", params=["Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B-Base"])
def qwen3_tokenizer(request):
    return AutoTokenizer.from_pretrained(request.param)


CALC = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "17*23"}}\n</tool_call>'
CALC_CALL = ("calculator", {"expression": "17*23"}, False)
ERROR = ("", {}, True)


@pytest.mark.parametrize(
    "turn_text, expected",
    [
        pytest.param("<think>\nok\n</think>\n\n<answer>391</answer><|im_end|>", [], id="final answer"),
        pytest.param("<think>\nok\n</think>\n\n" + CALC + "<|im_end|>", [CALC_CALL], id="one call after think"),
        pytest.param(CALC + "<|im_end|>", [CALC_CALL], id="one call, no think"),
        pytest.param(
            '<tool_call>\n{"name": "a", "arguments": {}}\n</tool_call>\n'
            '<tool_call>\n{"name": "b", "arguments": {"x": 1}}\n</tool_call><|im_end|>',
            [("a", {}, False), ("b", {"x": 1}, False)],
            id="two calls in order",
        ),
        pytest.param(CALC + "\nI will wait for the result.<|im_end|>", [CALC_CALL], id="text after the last call"),
        pytest.param(CALC + "<tool_response>999</tool_response><|im_end|>", [CALC_CALL], id="own tool response"),
        pytest.param("<think>\n" + CALC + "\n</think>\n\n<answer>3</answer><|im_end|>", [], id="call inside think"),
        pytest.param("<think>\n" + CALC + "<|im_end|>", [], id="call in an open think"),
        pytest.param('<tool_call>\n{"name": "a", "arguments"<|im_end|>', [], id="unclosed call"),
        pytest.param(CALC + "<|endoftext|>", [], id="ends with endoftext"),
        pytest.param(CALC, [], id="cut by the token limit"),
        pytest.param('<tool_call>\n{"name": calc}\n</tool_call><|im_end|>', [ERROR], id="bad JSON"),
        pytest.param('<tool_call>\n{"arguments": {}}\n</tool_call><|im_end|>', [ERROR], id="no name"),
        pytest.param(
            '<tool_call>\n{"name": "a", "arguments": "17*23"}\n</tool_call><|im_end|>',
            [ERROR],
            id="arguments not an object",
        ),
        pytest.param(
            '<tool_call>\n{"name": "a", "arguments": [["x", 1]]}\n</tool_call><|im_end|>',
            [ERROR],
            id="arguments a list of pairs",
        ),
        pytest.param(
            '<tool_call>\n{"name": 7, "arguments": {}}\n</tool_call><|im_end|>', [ERROR], id="name not a string"
        ),
        pytest.param('<tool_call>\n{"name": "a"}\n</tool_call><|im_end|>', [("a", {}, False)], id="no arguments"),
        pytest.param(
            CALC + "\n<tool_call>\n{oops}\n</tool_call><|im_end|>", [CALC_CALL, ERROR], id="good call, then bad call"
        ),
        pytest.param(
            '<tool_call>\n{"name": "a", "arguments": ' + "[" * 2000 + "]" * 2000 + "}\n</tool_call><|im_end|>",
            [ERROR],
            id="deeply nested arguments",
        ),
    ],
)
def test_qwen3_parse(qwen3_tokenizer, turn_text, expected):
    turn_ids = qwen3_tokenizer.encode(turn_text, add_special_tokens=False)
    calls = Qwen3ToolCallParser(qwen3_tokenizer).parse(turn_ids)
    assert [(c.name, c.arguments, c.error is not None) for c in calls] == expected


def test_qwen3_tool_response_text(qwen3_tokenizer):
    parser = Qwen3ToolCallParser(qwen3_tokenizer)
    assert parser.tool_response_text(["391"]) == (
        "\n<|im_start|>user\n<tool_response>\n391\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
    )
    assert parser.tool_response_text(["1", "2"]) == (
        "\n<|im_start|>user\n<tool_response>\n1\n</tool_response>\n<tool_response>\n2\n</tool_response>"
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    no_thinking = Qwen3ToolCallParser(qwen3_tokenizer, chat_template_kwargs={"enable_thinking": False})
    assert no_thinking.tool_response_text(["391"]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_qwen3_tool_response_text_matches_chat_template(qwen3_tokenizer):
    call = {"type": "function", "function": {"name": "f", "arguments": {}}}
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "R1"},
        {"role": "tool", "content": "R2"},
    ]
    rendered = qwen3_tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    assert rendered.endswith("<|im_end|>" + Qwen3ToolCallParser(qwen3_tokenizer).tool_response_text(["R1", "R2"]))


def broken():
    raise RuntimeError("boom")


def test_run_tool_calls():
    tools = {"calculator": calculator, "broken": broken}
    calls = [
        ToolCall("calculator", {"expression": "17*23"}),
        ToolCall("nope", {}),
        ToolCall("broken", {}),
        ToolCall("", {}, error="invalid tool call (bad JSON)"),
    ]
    assert run_tool_calls(calls, tools, max_chars=2048) == [
        "391",
        "Error: invalid tool call (unknown tool 'nope')",
        "Error: invalid tool call (boom)",
        "Error: invalid tool call (bad JSON)",
    ]
    assert run_tool_calls([ToolCall("calculator", {"expression": "123456789*1000"})], tools, max_chars=5) == ["12345"]


class _ScriptedSampler:
    """generate_and_get_log_probs returns scripted turns; it records each call."""

    def __init__(self, tokenizer, turns):
        self.tokenizer = tokenizer
        self.turns = [
            [tokenizer.encode(t, add_special_tokens=False) if t is not None else None for t in row] for row in turns
        ]
        self.calls = []

    def generate_and_get_log_probs(self, token_ids, max_new_tokens, *, append_to_previous=False):
        k = len(self.calls)
        self.calls.append((token_ids, list(max_new_tokens), append_to_previous))
        out = [self.turns[i][k][:limit] if ids else [] for i, (ids, limit) in enumerate(zip(token_ids, max_new_tokens))]
        return out, [[-0.5] * len(t) for t in out]


def test_generate_tool_turns_five_tool_turns(qwen3_tokenizer):
    tok = qwen3_tokenizer
    steps = ["17*23", "391+456", "847-129", "718/2", "359*3"]
    row0 = [
        f'<tool_call>\n{{"name": "calculator", "arguments": {{"expression": "{s}"}}}}\n</tool_call><|im_end|>'
        for s in steps
    ]
    row0.append("ANSWER: 391, 847, 718, 359, 1077<|im_end|>")
    row1 = ["<answer>7</answer><|im_end|>"] + [None] * 5  # no tool call: done after turn 1
    row2 = [CALC + "<|im_end|>", "<think>\nlong" * 400] + [None] * 4  # turn 2 is cut by its limit
    sampler = _ScriptedSampler(tok, [row0, row1, row2])
    parser = Qwen3ToolCallParser(tok)
    prompts = [[1, 2, 3], [4, 5], [6]]
    W = 400

    completions, logprobs, loss_masks = generate_tool_turns(
        sampler,
        prompts,
        tools={"calculator": calculator},
        parser=parser,
        max_turns=8,
        max_tool_response_chars=2048,
        max_completion_length=W,
    )

    results = ["391", "847", "718", "359", "1077"]
    responses = [tok.encode(parser.tool_response_text([r]), add_special_tokens=False) for r in results]
    expected0, expected_lp0 = [], []
    for k, turn in enumerate(sampler.turns[0]):
        expected0 += turn
        expected_lp0 += [-0.5] * len(turn)
        if k < len(responses):
            expected0 += responses[k]
            expected_lp0 += [0.0] * len(responses[k])
    assert completions[0] == expected0 and logprobs[0] == expected_lp0
    assert loss_masks[0] == [1.0 if lp else 0.0 for lp in expected_lp0]
    assert loss_masks[1] == [1.0] * len(completions[1])
    assert completions[1] == sampler.turns[1][0]
    assert len(completions[2]) == W and completions[2][: len(sampler.turns[2][0])] == sampler.turns[2][0]

    assert len(sampler.calls) == 6
    assert sampler.calls[0] == (prompts, [W, W, W], False)
    assert sampler.calls[1][0] == [responses[0], [], responses[0]] and sampler.calls[1][2] is True
    assert sampler.calls[2][0] == [responses[1], [], []]
    limit = W - len(sampler.turns[0][0]) - len(responses[0])
    assert sampler.calls[1][1][0] == limit and sampler.calls[1][1][1] == 0


def test_generate_tool_turns_stops_at_max_turns(qwen3_tokenizer):
    sampler = _ScriptedSampler(qwen3_tokenizer, [[CALC + "<|im_end|>"] * 3])
    completions, _, _ = generate_tool_turns(
        sampler,
        [[1]],
        tools={"calculator": calculator},
        parser=Qwen3ToolCallParser(qwen3_tokenizer),
        max_turns=2,
        max_tool_response_chars=2048,
        max_completion_length=1000,
    )
    assert len(sampler.calls) == 2
    assert qwen3_tokenizer.decode(completions[0]).count("<tool_call>") == 2


def test_generate_tool_turns_stops_when_tool_responses_do_not_fit(qwen3_tokenizer):
    tok = qwen3_tokenizer
    parser = Qwen3ToolCallParser(tok)
    turn = CALC + "<|im_end|>"
    sampler = _ScriptedSampler(tok, [[turn, "ok<|im_end|>"], ["x" + turn, None], ["x y" + turn, None]])
    assert [len(row[0]) for row in sampler.turns] == [len(sampler.turns[0][0]) + k for k in range(3)]
    response = tok.encode(parser.tool_response_text(["391"]), add_special_tokens=False)
    W = len(sampler.turns[1][0]) + len(response)  # row 0 leaves one token, row 1 fills W, row 2 is one token over
    completions, _, _ = generate_tool_turns(
        sampler,
        [[1], [2], [3]],
        tools={"calculator": calculator},
        parser=parser,
        max_turns=2,
        max_tool_response_chars=2048,
        max_completion_length=W,
    )
    assert sampler.calls[1] == ([response, [], []], [1, 0, 0], True)
    assert len(completions[0]) == W
    assert completions[1:] == [sampler.turns[1][0], sampler.turns[2][0]]


def test_tokenize_prompts_writes_tool_schemas(qwen3_tokenizer):
    from datasets import Dataset
    from ttml.trainers.grpo_trainer.rollout_batch_source import tokenize_prompts

    chat = Dataset.from_list([{"prompt": [{"role": "user", "content": "What is 17*23?"}], "answer": 391}])
    prompts, extra = tokenize_prompts(chat, qwen3_tokenizer, 1, tools=[calculator])
    text = qwen3_tokenizer.decode(prompts[0])
    assert '"name": "calculator"' in text and text.endswith("<|im_start|>assistant\n")
    assert extra == {"answer": [391]}
    plain = Dataset.from_list([{"prompt": "plain text", "answer": 1}])
    prompts, _ = tokenize_prompts(plain, qwen3_tokenizer, 1, tools=[calculator])
    assert prompts == [qwen3_tokenizer.encode("plain text", add_special_tokens=False)]


def _stub_sampler():
    """The host state of a 2-slot TTTRolloutSampler; any device call fails."""
    from ttml.trainers.grpo_trainer.remote_rollout.ttt_rollout_sampler import TTTRolloutSampler

    sampler = types.SimpleNamespace(
        model_args=[types.SimpleNamespace(max_seq_len=1344)],
        _paged_cache_max_seq_len=1344,
        _slots_per_call=2,
        _data_parallel=1,
        _max_batch_size_per_dp=2,
        _pad_token_id=0,
        _sampling_warmed_up=True,
        _sampling_params=None,
        _seed_rng=None,
    )
    sampler._prepare_prompt_batch = lambda *args: TTTRolloutSampler._prepare_prompt_batch(sampler, *args)
    return sampler


def test_every_row_reserves_the_largest_limit(expect_error):
    from ttml.trainers.grpo_trainer.remote_rollout.ttt_rollout_sampler import TTTRolloutSampler

    sampler = _stub_sampler()
    # Decode runs every row for the largest limit, so row 0 needs 1000 + 400 positions, not 1000 + 10.
    with expect_error(ValueError, "longer than 944 tokens"):
        TTTRolloutSampler._generate_impl(
            sampler,
            [[1] * 1000, [1] * 10],
            max_new_tokens=400,
            enable_trace=True,
            stop_at_eos=True,
            collect_logprobs=True,
            row_max_new_tokens=[10, 400],
        )


def test_a_failed_call_clears_the_row_histories(expect_error):
    from ttml.trainers.grpo_trainer.remote_rollout.ttt_rollout_sampler import TTTRolloutSampler

    sampler = _stub_sampler()
    sampler._histories = [[1, 2], [3]]
    with expect_error(AttributeError, "_reset_kv_cache"):
        TTTRolloutSampler._generate_impl(
            sampler, [[1], [2]], max_new_tokens=4, enable_trace=True, stop_at_eos=True, collect_logprobs=True
        )
    assert sampler._histories is None


# ---------------------------------------------------------------- device tests (one Blackhole chip)

TASK = (
    "Compute these five steps one at a time. Step 1: {a} multiplied by {b}. Step 2: add {c} to the result of step 1. "
    "Step 3: subtract {d} from the result of step 2. Step 4: divide the result of step 3 by 2. "
    "Step 5: multiply the result of step 4 by 3. For each step, call the calculator with only that step, "
    "then wait for its result before the next step. After step 5, reply with 'ANSWER: ' followed by the five "
    "results in order, separated by commas."
)
NUMBERS = dict(a=17, b=23, c=456, d=129)
OTHER_NUMBERS = dict(a=1234, b=56, c=78901, d=2345)


@pytest.fixture(scope="module")
def sampler():
    import ttnn
    from _ttt_sampler_utils import open_sampler
    from ttml.trainers import MultiTurnConfig

    if not ttnn.get_device_ids():
        pytest.skip("needs a Blackhole chip")
    with open_sampler(
        dummy_weights=False,
        model_source=MODEL_ID,
        max_batch_size=2,
        max_seq_len=2048,
        multi_turn=MultiTurnConfig(max_turns=3),
        tools=[calculator],
    ) as s:
        yield s


def _task_ids(tokenizer, numbers, **template_kwargs):
    messages = [{"role": "user", "content": TASK.format(**numbers)}]
    return tokenizer.apply_chat_template(
        messages, tools=[calculator], add_generation_prompt=True, tokenize=True, return_dict=False, **template_kwargs
    )


def _record_prefill(monkeypatch, sampler):
    """(start_pos, empty_slots, seeds) of each prefill."""
    calls = []
    prefill = sampler.generator.prefill_forward_text

    def spy(*args, **kwargs):
        calls.append(
            (kwargs.get("start_pos"), kwargs.get("empty_slots"), getattr(kwargs.get("sampling_params"), "seed", None))
        )
        return prefill(*args, **kwargs)

    monkeypatch.setattr(sampler.generator, "prefill_forward_text", spy)
    return calls


@pytest.mark.requires_device
@pytest.mark.timeout(600)
def test_append_to_previous_matches_full_prefill(sampler, monkeypatch):
    tok = sampler.tokenizer
    prompts = [_task_ids(tok, NUMBERS), _task_ids(tok, OTHER_NUMBERS)]
    first, _ = sampler.generate_and_get_log_probs(prompts, [16, 24])
    response = tok.encode(Qwen3ToolCallParser(tok).tool_response_text(["391"]), add_special_tokens=False)
    appended = [[], response]  # Row 0 stays idle, so the prefill runs on one row of the page table.
    start_pos = len(prompts[1]) + len(first[1]) - 1
    # The generator floors start_pos to a multiple of 64; from 128 on, the prefill skips cached tokens.
    assert start_pos >= 128
    histories = list(sampler._worker._histories)

    calls = _record_prefill(monkeypatch, sampler)
    infill, infill_lp = sampler.generate_and_get_log_probs(appended, [0, 32], append_to_previous=True)
    monkeypatch.undo()
    assert [(s, slots) for s, slots, _ in calls] == [([start_pos], [1])]

    # The prefill reads the earlier tokens from the KV cache: without them the result changes.
    sampler._reset_kv_cache()
    sampler._worker._histories = histories
    without_cache, _ = sampler.generate_and_get_log_probs(appended, [0, 32], append_to_previous=True)
    assert without_cache != infill

    # Greedy tokens can differ at near-ties (cached K/V come from decode), so compare up to the first difference.
    (full,), (full_lp,) = sampler.generate_and_get_log_probs([prompts[1] + first[1] + response], [32])
    assert infill[1][0] == full[0]
    n = next((k for k, (x, y) in enumerate(zip(infill[1], full)) if x != y), min(len(infill[1]), len(full)))
    gap = np.mean(np.abs(np.subtract(infill_lp[1][:n], full_lp[:n])))
    # p150b: 0.048 on this row; p100: 0.054 on one row (the log does not name it). Bound: about 1.5 x 0.054.
    assert n >= 8 and gap < 0.08, f"{n} tokens compared, mean log-prob gap {gap}"


@pytest.mark.requires_device
@pytest.mark.timeout(600)
def test_append_to_previous_rules(sampler, expect_error, monkeypatch):
    tok = sampler.tokenizer
    prompts = [_task_ids(tok, NUMBERS), _task_ids(tok, OTHER_NUMBERS)]
    sampler.generate_and_get_log_probs(prompts, [16, 16])
    with expect_error(ValueError, "one non-negative limit for each of the 2 rows"):
        sampler.generate_and_get_log_probs(prompts, [16])
    with expect_error(ValueError, "rows; the previous call had 2"):
        sampler.generate_and_get_log_probs([[1]], [4], append_to_previous=True)
    with expect_error(ValueError, "at least one row"):
        sampler.generate_and_get_log_probs([[], []], [0, 0], append_to_previous=True)
    with expect_error(ValueError, r"max_new_tokens >= 1"):
        sampler.generate_and_get_log_probs([[1], []], [0, 0], append_to_previous=True)
    calls = _record_prefill(monkeypatch, sampler)
    decode_seeds = []
    decode = sampler.generator.decode_forward
    monkeypatch.setattr(
        sampler.generator,
        "decode_forward",
        lambda *a, **k: decode_seeds.append(k["sampling_params"].seed) or decode(*a, **k),
    )
    out, _ = sampler.generate_and_get_log_probs(
        [[], tok.encode("\nok", add_special_tokens=False)], [0, 4], append_to_previous=True
    )
    monkeypatch.undo()
    assert [len(c) for c in out] == [0, 4]
    assert [(slots, seeds) for _, slots, seeds in calls] == [([1], [decode_seeds[0][1]])]
    with expect_error(ValueError, "row 0 is idle"):
        sampler.generate_and_get_log_probs([[1], [1]], [4, 4], append_to_previous=True)


@pytest.mark.requires_device
@pytest.mark.timeout(600)
def test_max_new_tokens_per_row(sampler):
    tok = sampler.tokenizer
    prompts = [_task_ids(tok, NUMBERS), _task_ids(tok, OTHER_NUMBERS)]
    completions, logprobs = sampler.generate_and_get_log_probs(prompts, [5, 17])
    assert [len(c) for c in completions] == [5, 17]
    assert [len(lp) for lp in logprobs] == [5, 17]
    completions, logprobs = sampler.generate_and_get_log_probs(prompts, [0, 5])
    assert [len(c) for c in completions] == [0, 5] and [len(lp) for lp in logprobs] == [0, 5]


class _CallEachTurn(Qwen3ToolCallParser):
    """Calls the calculator after each turn, whatever the model writes."""

    def parse(self, turn_ids):
        return [ToolCall("calculator", {"expression": "17*23"})]


@pytest.mark.requires_device
@pytest.mark.timeout(600)
def test_generate_masks_each_tool_response(sampler, monkeypatch):
    tok = sampler.tokenizer
    no_thinking = {"enable_thinking": False}
    parser = _CallEachTurn(tok, chat_template_kwargs=no_thinking)
    monkeypatch.setattr(sampler._worker, "_tool_call_parser", parser)
    calls = _record_prefill(monkeypatch, sampler)
    batch = sampler.generate([_task_ids(tok, NUMBERS, **no_thinking)])
    monkeypatch.undo()

    completion = batch.completions[0]
    response = tok.encode(parser.tool_response_text(["391"]), add_special_tokens=False)
    starts = [i for i in range(len(completion)) if completion[i : i + len(response)] == response]
    assert len(starts) == 2, "max_turns 3 gives 2 tool responses"
    assert len(calls) == 3 and all(s[0] > 0 for s, _, _ in calls[1:]), "each tool-response turn must be infilled"
    expected = [1.0] * len(completion)
    for s in starts:
        expected[s : s + len(response)] = [0.0] * len(response)
    assert batch.loss_mask[0, : len(completion)].tolist() == expected
    assert all(batch.logprobs[0, s : s + len(response)].tolist() == [0.0] * len(response) for s in starts)
