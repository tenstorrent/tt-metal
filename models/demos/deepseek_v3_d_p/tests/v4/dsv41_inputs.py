# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""V4.1 Flash prefill fixtures. Lengths count real tokens, including the chat prefix."""

import bz2
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

_BOOK = Path(__file__).resolve().parents[4] / "ttt_compat/tests/tale-of-two-cities.txt.bz2"
_REQUEST = "Recite the Project Gutenberg text of A Tale of Two Cities by Charles Dickens, from the start."


def _prefix(ids: list[int], length: int) -> torch.Tensor:
    if type(length) is not int or not 0 < length <= len(ids):
        raise ValueError(f"Expected a token count in [1, {len(ids)}], got {length!r}")
    return torch.tensor(ids[:length], dtype=torch.int64)


def accuracy_tokens(checkpoint: Path, length: int = 56320) -> torch.Tensor:
    """Rebuild the model turn used for the native accuracy golden."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": _REQUEST}], add_generation_prompt=True, tokenize=False
    )
    with bz2.open(_BOOK, "rt", encoding="utf-8") as book:
        # The frozen producer tokenizes the assistant's text separately at this boundary.
        ids = tokenizer.encode(prefix, add_special_tokens=False) + tokenizer.encode(
            book.read(), add_special_tokens=False
        )
    return _prefix(ids, length)


def timing_tokens(agentic_cc: Path, length: int) -> torch.Tensor:
    """Read a prefix of the pretokenized agentic_cc trace used for long contexts."""
    record = json.loads(agentic_cc.read_text(encoding="utf-8"))
    ids = record["token_ids"]
    if record["name"] != "agentic_cc" or record["n"] != len(ids):
        raise ValueError(f"{agentic_cc}: inconsistent agentic_cc metadata")
    if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != record["sha256"]:
        raise ValueError(f"{agentic_cc}: token digest mismatch")
    return _prefix(ids, length)
