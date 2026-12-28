# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Format the direct-answer prompts with the released tokenizer and chat template."""

import json
import os
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

ck = Path(os.environ["GLM54_HF_MODEL"])
tok = Tokenizer.from_file(str(ck / "tokenizer.json"))
template = ImmutableSandboxedEnvironment(
    trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
).from_string((ck / "chat_template.jinja").read_text())
stop = set(json.loads((ck / "generation_config.json").read_text())["eos_token_id"])
questions = [
    "What is the capital of France? Answer in one word.",
    "What is the capital of Japan? Answer in one word.",
    "What is the capital of Paris?",
]
MAX_STEPS = 80
NEEDLE = "7413"


def _long_question() -> str:
    """About 12k tokens with one fact near the start, so sparse attention has to find it across several chunks."""
    notes = [
        f"Entry {i}: the crew checked pump {i % 17} and logged a reading of {100 + i * 7 % 83} units."
        for i in range(600)
    ]
    notes.insert(40, f"Entry 40b: the access code of the Kestrel station is {NEEDLE}.")
    return "\n".join(notes) + "\n\nWhat is the access code of the Kestrel station? Answer with the number only."


_selected = os.environ.get("GLM54_PROMPTS", "paris")
if _selected == "paris":
    questions = questions[-1:]
elif _selected == "all":
    questions.append(_long_question())


def prompt(q):
    text = template.render(messages=[dict(role="user", content=q)], add_generation_prompt=True, reasoning_effort="low")
    assert text.endswith("<think>") and q in text
    text += "</think>"
    ids = tok.encode(text, add_special_tokens=False).ids
    assert tok.decode(ids, skip_special_tokens=False) == text
    return text, ids
