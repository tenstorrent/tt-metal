# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Calculator tool, prompts, data and rewards of the calc-gsm8k tool-calling example."""

from __future__ import annotations

import ast
import math
import re
from typing import List, Optional

from datasets import Dataset, load_dataset
from transformers.utils import get_json_schema
from ttml.datasets.gsm8k import ANSWER_CLOSE, ANSWER_OPEN
from ttml.trainers import Tool

SYSTEM_PROMPT = (
    "You are a careful math assistant. Solve the problem step by step. "
    "Think inside <think></think> and use the calculator tool for every arithmetic operation: reason about the "
    "step, call the tool, then continue from its result. "
    f"When you are done, give the final numeric answer as {ANSWER_OPEN}number{ANSWER_CLOSE}."
)

# Anything else (names, calls, attributes, **, //, %, comparisons, strings, ...) is rejected before eval() runs.
_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.UAdd,
    ast.USub,
)
_MAX_EXPR_CHARS = 200
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_TOOL_RESPONSE_RE = re.compile(r"<tool_response>\n(.*?)\n</tool_response>", re.S)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
# "a <op> b ... = <number>" in a turn: a step computed without the calculator.
_INLINE_ARITH_RE = re.compile(r"\d[\d,.]*%?\s*[-+*/×÷x]\s*[$(]?\s*\d[^=\n<]{0,60}?=\s*\$?\s*-?\d")


def format_number(value) -> str:
    """Integers as plain digits; other values rounded to 6 decimals. Float noise is absorbed: 5/13*260 -> "100"."""
    value = float(value) if not isinstance(value, int) else value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("result is not a finite number")
        if abs(value - round(value)) < 1e-9 * max(1.0, abs(value)):
            value = int(round(value))
    if isinstance(value, int):
        return str(value)
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def calculator(expression: str) -> str:
    """
    Evaluate an arithmetic expression and return the result.

    Args:
        expression: The arithmetic expression to evaluate. Only numbers, + - * / and parentheses are allowed, e.g. "(56 - 23) * 2".
    """
    expr = str(expression).strip()
    try:
        if len(expr) > _MAX_EXPR_CHARS:
            raise ValueError(f"expression longer than {_MAX_EXPR_CHARS} characters")
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_NODES):
                raise ValueError(f"only numbers, + - * / and parentheses are allowed (found {type(node).__name__})")
            if isinstance(node, ast.Constant) and type(node.value) not in (int, float):
                raise ValueError(f"only numbers are allowed (found {node.value!r})")
        return format_number(eval(compile(tree, "<calculator>", "eval"), {"__builtins__": {}}, {}))
    except ZeroDivisionError:
        return "Error: division by zero"
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        return f"Error: could not evaluate {expression!r} ({exc})"


class CalculatorTool(Tool):
    """``calculator`` with the schema that transformers makes from its docstring, as in the SFT data."""

    name = "calculator"
    description = get_json_schema(calculator)["function"]["description"]
    parameters = get_json_schema(calculator)["function"]["parameters"]

    def schema(self) -> dict:
        return get_json_schema(calculator)

    def call(self, arguments: dict) -> str:
        return calculator(**arguments)


def _prompt(question: str) -> list:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question.strip()}]


def load_calc_gsm8k(split: str) -> Dataset:
    ds = load_dataset("MU-NLPC/Calc-gsm8k", split=split)
    return ds.map(
        lambda row: {"prompt": _prompt(row["question"]), "answer": float(row["result_float"])},
        remove_columns=ds.column_names,
    )


def load_gsm_hard() -> Dataset:
    """Eval only: the 1,319 GSM8K test questions with larger numbers."""
    ds = load_dataset("reasoning-machines/gsm-hard", split="train")
    return ds.map(
        lambda row: {"prompt": _prompt(row["input"]), "answer": float(row["target"])}, remove_columns=ds.column_names
    )


def float_gold(value) -> str:
    """Gold answer string as GSM8K writes it: 1600.0 -> "1600", 3244047.0999999996 -> "3244047.1"."""
    x = float(str(value).replace(",", "").replace("_", "").strip())
    if x.is_integer():
        return str(int(x))
    return f"{x:.6f}".rstrip("0").rstrip(".")


def _parse_number(text: str) -> Optional[float]:
    text = text.strip().replace(",", "").replace("_", "").replace("$", "").replace("%", "").rstrip(".")
    try:
        return float(text)
    except ValueError:
        return None


def extract_answer(text: str) -> Optional[float]:
    """Last number inside the last <answer>...</answer> block, with the <think> blocks removed."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    blocks = re.findall(re.escape(ANSWER_OPEN) + r"(.*?)" + re.escape(ANSWER_CLOSE), text, flags=re.S)
    if not blocks:
        return None
    nums = _NUM_RE.findall(blocks[-1])
    return _parse_number(nums[-1]) if nums else None


def _matches(pred: Optional[float], gold: float) -> bool:
    if pred is None or gold is None or math.isnan(gold):
        return False
    return math.isclose(pred, gold, rel_tol=1e-6, abs_tol=1e-6)


def correctness_reward(completions, answer, **kwargs) -> List[float]:
    """1.0 if the number in the last <answer> of the final turn equals the gold answer."""
    return [
        1.0 if _matches(extract_answer(c.rsplit("</tool_response>", 1)[-1]), gold) else 0.0
        for c, gold in zip(completions, answer)
    ]


def tool_use_reward(completions, **kwargs) -> List[float]:
    """0.1 if the rollout called the calculator, no call failed, and no step was computed inline."""

    def score(text: str) -> float:
        results = _TOOL_RESPONSE_RE.findall(text)
        ok = results and not any(r.startswith("Error") for r in results)
        return 0.1 if ok and not _INLINE_ARITH_RE.search(_TOOL_RESPONSE_RE.sub("", text)) else 0.0

    return [score(c) for c in completions]


def no_answer_penalty(completions, **kwargs) -> List[float]:
    """-0.3 if the final turn has no number in an <answer> block."""
    return [-0.3 if extract_answer(c.rsplit("</tool_response>", 1)[-1]) is None else 0.0 for c in completions]


def repeated_call_penalty(completions, **kwargs) -> List[float]:
    """-0.05 for each tool call that repeats an earlier call of the rollout. Only calls that ran count; whitespace is
    ignored."""

    def score(text: str) -> float:
        turns = text.split("</tool_response>")[:-1]
        calls = [re.sub(r"\s", "", c) for t in turns for c in _TOOL_CALL_RE.findall(t.rsplit("</think>", 1)[-1])]
        return -0.05 * (len(calls) - len(set(calls)))

    return [score(c) for c in completions]


def tool_call_stats(completions: List[str]) -> dict:
    """Tool calls of the rollouts, as means over the rollouts."""
    results = [_TOOL_RESPONSE_RE.findall(c) for c in completions]
    n = max(1, len(completions))
    return {
        "tool_calls_per_rollout": sum(len(r) for r in results) / n,
        "failed_tool_calls_per_rollout": sum(x.startswith("Error") for r in results for x in r) / n,
        "rollouts_with_tool_call": sum(bool(r) for r in results) / n,
        "rollouts_with_answer": sum(ANSWER_OPEN in c.rsplit("</tool_response>", 1)[-1] for c in completions) / n,
    }
