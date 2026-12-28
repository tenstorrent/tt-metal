# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tool calling for multi-turn GRPO rollouts: the tool-call parser of each model family,
and the turn loop on top of a sampler's ``generate_and_get_log_probs``."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import groupby
from typing import Any, Callable, List, Mapping, Optional, Tuple

import numpy as np


@dataclass
class ToolCall:
    name: str
    arguments: dict
    error: Optional[str] = None


class ToolCallParser(ABC):
    """Tool-call protocol of one model family."""

    def __init__(self, tokenizer: Any, chat_template_kwargs: Optional[Mapping[str, Any]] = None) -> None:
        self.tokenizer = tokenizer
        self.chat_template_kwargs = dict(chat_template_kwargs or {})

    @abstractmethod
    def parse(self, turn_ids: List[int]) -> List[ToolCall]:
        """Tool calls of one finished assistant turn, in order. Empty: the turn is final."""

    @abstractmethod
    def tool_response_text(self, results: List[str]) -> str:
        """Text after the turn: one user turn with all results, then the header of the next assistant turn."""


class Qwen3ToolCallParser(ToolCallParser):
    """A turn that ends with <|im_end|> calls the tools in its complete <tool_call>{...}</tool_call> pairs after </think>."""

    _CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

    def __init__(self, tokenizer: Any, chat_template_kwargs: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(tokenizer, chat_template_kwargs)
        self._end_of_turn_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def parse(self, turn_ids: List[int]) -> List[ToolCall]:
        if not turn_ids or turn_ids[-1] != self._end_of_turn_id:
            return []
        text = self.tokenizer.decode(turn_ids)
        if "<think>" in text:
            if "</think>" not in text:
                return []
            text = text.rsplit("</think>", 1)[1]
        calls = []
        for body in self._CALL.findall(text):
            try:
                call = json.loads(body)
                name, arguments = call["name"], call.get("arguments", {})
                if not isinstance(name, str) or not isinstance(arguments, dict):
                    raise TypeError("the name must be a string and the arguments an object")
                calls.append(ToolCall(name=name, arguments=arguments))
            except (ValueError, KeyError, TypeError, RecursionError) as e:
                calls.append(ToolCall(name="", arguments={}, error=f"invalid tool call ({e})"))
        return calls

    def tool_response_text(self, results: List[str]) -> str:
        # The reasoning block makes the template render the dummy turn the same with and without the tool messages.
        call = {"type": "function", "function": {"name": "f", "arguments": {}}}
        turn = [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "<think>\nr\n</think>\n\n", "tool_calls": [call]},
        ]
        prefix = self.tokenizer.apply_chat_template(turn, tokenize=False, **self.chat_template_kwargs)
        prefix = prefix[: prefix.rindex("<|im_end|>") + len("<|im_end|>")]
        full = self.tokenizer.apply_chat_template(
            turn + [{"role": "tool", "content": r} for r in results],
            add_generation_prompt=True,
            tokenize=False,
            **self.chat_template_kwargs,
        )
        if not full.startswith(prefix):
            raise ValueError("the chat template renders the turn differently before the tool messages")
        return full[len(prefix) :]


def run_tool_calls(calls: List[ToolCall], tools: Mapping[str, Callable[..., str]], max_chars: int) -> List[str]:
    """Run each call in order. Errors go back to the model as the tool response."""
    results = []
    for call in calls:
        tool = tools.get(call.name)
        if call.error is not None:
            result = f"Error: {call.error}"
        elif tool is None:
            result = f"Error: invalid tool call (unknown tool {call.name!r})"
        else:
            try:
                result = str(tool(**call.arguments))
            except Exception as e:
                result = f"Error: invalid tool call ({e})"
        results.append(result[:max_chars])
    return results


def tool_response_texts(
    tokenizer: Any, completions: List[List[int]], loss_mask: Optional[np.ndarray]
) -> List[List[str]]:
    """The decoded tool responses that generate_tool_turns appended to each completion: its runs of loss-mask 0.0."""
    if loss_mask is None:
        return [[] for _ in completions]
    return [
        [
            tokenizer.decode([t for t, _ in run], skip_special_tokens=True)
            for appended, run in groupby(zip(c, mask[: len(c)]), key=lambda x: x[1] == 0.0)
            if appended
        ]
        for c, mask in zip(completions, loss_mask)
    ]


def generate_tool_turns(
    sampler: Any,
    prompts: List[List[int]],
    *,
    tools: Mapping[str, Callable[..., str]],
    parser: ToolCallParser,
    max_turns: int,
    max_tool_response_chars: int,
    max_completion_length: int,
) -> Tuple[List[List[int]], List[List[float]], List[List[float]]]:
    """Up to max_turns assistant turns per prompt. After each turn, run its tool calls and append the tool responses;
    the sampler prefills from the last cached token. Returns (completions, logprobs, loss_masks); tool-response tokens
    have log-prob 0.0 and loss mask 0.0. A row ends when its turn has no tool call, when a turn reaches its token
    limit, or when the tool responses do not fit max_completion_length."""
    completions, logprobs = sampler.generate_and_get_log_probs(prompts, [max_completion_length] * len(prompts))
    loss_masks = [[1.0] * len(c) for c in completions]
    turns = [list(c) for c in completions]
    active = [True] * len(prompts)
    for _ in range(max_turns - 1):
        appended: List[List[int]] = [[] for _ in prompts]
        for i in range(len(prompts)):
            calls = parser.parse(turns[i]) if active[i] else []
            if calls:
                text = parser.tool_response_text(run_tool_calls(calls, tools, max_tool_response_chars))
                tokens = parser.tokenizer.encode(text, add_special_tokens=False)
                if len(completions[i]) + len(tokens) < max_completion_length:
                    appended[i] = tokens
            active[i] = bool(appended[i])
        if not any(active):
            break
        limits = [max_completion_length - len(c) - len(a) if a else 0 for c, a in zip(completions, appended)]
        turns, turn_logprobs = sampler.generate_and_get_log_probs(appended, limits, append_to_previous=True)
        for i, tokens in enumerate(appended):
            if tokens:
                completions[i] += tokens + turns[i]
                logprobs[i] += [0.0] * len(tokens) + turn_logprobs[i]
                loss_masks[i] += [0.0] * len(tokens) + [1.0] * len(turns[i])
    return completions, logprobs, loss_masks
