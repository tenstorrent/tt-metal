# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Deterministic teacher-forced text, with a tool-result mask and optional code prefix."""

import base64
import json
import subprocess
from pathlib import Path

import tiktoken
import torch


def tekken(snapshot):
    # Load v15 text BPE directly. A control token's rank is already absolute.
    data = json.loads((snapshot / "tekken.json").read_text())
    cfg = data["config"]
    base = cfg["default_num_special_tokens"]
    ranks = {base64.b64decode(w["token_bytes"]): base + w["rank"] for w in data["vocab"]}
    special = {s["token_str"]: s["rank"] for s in data["special_tokens"]}
    assert max(ranks.values()) == cfg["default_vocab_size"] - 1
    return tiktoken.Encoding(name="tekken-v15", pat_str=cfg["pattern"], mergeable_ranks=ranks, special_tokens=special)


def code_excerpt(tokenizer, count):
    # Pin the source independently of any ongoing edits in the checkout.
    base = "3f6678421d2afb0db40f61eef5eaaaa2932b7a7a"

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=Path(__file__).parent, text=True)

    paths = git("ls-tree", "--full-tree", "-r", "--name-only", base).splitlines()
    ids = []
    for path in paths:
        if path.startswith("models/demos/") and "/tt/" in path and path.endswith(".py"):
            ids.extend(tokenizer.encode_ordinary(f"\n# {path}\n" + git("show", f"{base}:{path}")))
            if len(ids) >= count:
                return ids[:count]
    raise ValueError("Source excerpt shorter than requested")


def examples(tokenizer, prefix_length=0):
    # The first 512 tokens after the optional long prefix are the same for both tests.
    prompt = """<s>[SYSTEM_PROMPT]You help maintain numerical Python code. Explain your reasoning and check boundary cases.[/SYSTEM_PROMPT]"""
    tokens = tokenizer.encode(prompt, allowed_special="all")
    keep = [True] * len(tokens)

    def append(text, score=True):
        ids = tokenizer.encode(text, allowed_special="all")
        tokens.extend(ids)
        keep.extend([score] * len(ids))

    if prefix_length:
        append("[INST]Read the repository files for context.[/INST][TOOL_CALLS]read_files[ARGS]{}")
        append("[TOOL_RESULTS]", False)
        count = prefix_length - len(tokens) - 1
        tokens.extend(code_excerpt(tokenizer, count))
        keep.extend([False] * count)
        append("[/TOOL_RESULTS]", False)
        assert len(tokens) == prefix_length

    append(
        """[INST]A bag contains three red balls and two blue balls. Draw two without replacement. What is the probability that the colors differ? Show two ways to check the answer.[/INST][THINK]There are five choices for the first draw and four for the next. If I count ordered pairs I need both orders, red then blue and blue then red. Their probabilities are equal. I can check by counting unordered pairs instead.[/THINK]The probability is 3/5.

For ordered draws, add the two possible orders:
(3/5)(2/4) + (2/5)(3/4) = 12/20 = 3/5.

For unordered draws, there are 5 choose 2 = 10 possible pairs. Exactly 3 × 2 = 6 of them have different colors, so the probability is 6/10 = 3/5.</s>[INST]Check the helper in probability.py. Does it handle arbitrary nonnegative integer counts and a bag with fewer than two balls?[/INST][TOOL_CALLS]read_file[ARGS]{"path":"probability.py"}"""
    )
    append(
        """[TOOL_RESULTS]def different(red, blue):
    total = red + blue
    return red * blue / (total * (total - 1))
[/TOOL_RESULTS]""",
        False,
    )
    append(
        """[THINK]The numerator counts unordered pairs, but the denominator counts ordered pairs. Multiplying the numerator by two is enough for valid totals. A draw without replacement is undefined if there are fewer than two balls. The function should signal that explicitly. The one-color case is valid if there are at least two balls and has probability zero.[/THINK]The helper misses one draw order and divides by zero for bags with fewer than two balls. I would use exact fractions and raise a clear error for impossible draws.

```python
from fractions import Fraction


def different(red: int, blue: int) -> Fraction:
    if red < 0 or blue < 0:
        raise ValueError("counts must be nonnegative")
    n = red + blue
    if n < 2:
        raise ValueError("need two balls to draw without replacement")
    return Fraction(2 * red * blue, n * (n - 1))


assert different(3, 2) == Fraction(3, 5)
assert different(2, 3) == different(3, 2)
assert different(0, 2) == 0
assert different(1, 1) == 1
```

The tests cover the original example, symmetry, a bag with one color, and a two-ball bag containing both colors. Also check that negative counts and a one-ball bag raise ValueError.</s>"""
    )
    n = prefix_length + 512
    assert len(tokens) >= n
    # Position i predicts token i+1. Exclude distributions predicting tool results.
    return dict(input_ids=torch.tensor(tokens[:n]), score_mask=torch.tensor(keep[1 : n + 1]))
