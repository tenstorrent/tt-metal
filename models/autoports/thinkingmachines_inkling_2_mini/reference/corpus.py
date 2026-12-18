# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fixed text-only inputs for teacher forcing. The tool result is a fixture."""

from tokenizers import Tokenizer


def chat(snapshot, prefill=0):
    from transformers.utils.chat_template_utils import render_jinja_template

    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    tools = [
        dict(
            name="run_tests",
            description="Run one test module and report the result",
            parameters={"type": "object", "properties": {"module": {"type": "string"}}, "required": ["module"]},
        )
    ]
    messages = [
        dict(role="system", content="You are a careful Python developer. Explain the algorithm and include a test."),
        dict(
            role="user",
            content="Given a sorted list of integers, find the first position where x could be inserted. "
            "Use logarithmic time, prove the answer is correct, and check duplicates and empty lists.",
        ),
        dict(
            role="assistant",
            content=(
                "The search keeps a half-open range [lo, hi). Values before lo are strictly less than x. "
                "Values from hi onward are at least x. Both conditions hold initially because the two outer ranges are empty.\n\n"
                "```python\ndef lower_bound(values, x):\n    lo, hi = 0, len(values)\n"
                "    while lo < hi:\n        mid = (lo + hi) // 2\n        if values[mid] < x:\n"
                "            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n```\n\n"
                "When values[mid] is less than x, sorted order rules out all positions through mid. "
                "Otherwise mid already holds a value at least x, so it can serve as the upper bound. "
                "Each step preserves both conditions and at least halves the number of unchecked values. "
                "At termination lo equals hi, so lo is the first valid index. "
                "Time is O(log n) and the algorithm uses O(1) extra space.\n\n"
                "```python\ndef test_lower_bound():\n    assert lower_bound([], 7) == 0\n"
                "    assert lower_bound([1, 3, 3, 5], 3) == 1\n    assert lower_bound([1, 2], 4) == 2\n```"
            ),
        ),
        dict(role="user", content="Run the tests in test_search. Does this also work with negative values?"),
        dict(
            role="assistant",
            content="",
            tool_calls=[dict(function=dict(name="run_tests", arguments={"module": "test_search"}))],
        ),
        dict(role="tool", name="run_tests", content="test_search.py .  [100%]\n1 passed in 0.03s"),
        dict(
            role="assistant",
            content="The test passed. The algorithm uses only comparisons between values, so their signs do not matter. "
            "For example, lower_bound([-8, -3, -3, 2], -3) returns 1.",
        ),
    ]
    rendered, _ = render_jinja_template(
        [messages], tools=tools, chat_template=(snapshot / "chat_template.jinja").read_text()
    )
    ids = encode(rendered[0])
    if prefill:
        # Place a variable-length prior transcript inside the user turn. Keep the scored tail identical.
        split = ids.index(tokenizer.token_to_id("<|message_user|>")) + 2
        tail = ids[split:]
        ids = ids[:split] + encode("Prior search tests from CI follow.\n")
        end = encode("\nEnd of prior tests.\n\n")
        if len(ids) + len(end) > prefill:
            raise ValueError("Prefill too short for the chat header")
        i = 0
        while len(ids) + len(end) < prefill:
            values = sorted((i * 37 + j * 19) % 113 - 56 for j in range(i % 17))
            x = i % 79 - 39
            count = sum(v < x for v in values)
            ids.extend(encode(f"Case {i} passed. lower_bound({values}, {x}) returned {count}.\n"))
            i += 1
        ids = ids[: prefill - len(end)] + end + tail
    return ids


def score_mask(ids, tokenizer):
    """Mask logits by the role of the next token. No tool-generated content enters the metric."""
    tool = tokenizer.token_to_id("<|message_tool|>")
    end = tokenizer.token_to_id("<|end_message|>")
    in_tool = False
    mask = []
    for token in ids:
        in_tool = in_tool or token == tool
        mask.append(not in_tool)
        if token == end:
            in_tool = False
    return mask[1:] + [True]
