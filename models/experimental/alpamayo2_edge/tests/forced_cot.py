# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""A fixed long teacher-forcing CoT, shared by the official capture and the TT decode, expert and e2e tests.

Sampled CoTs on synthetic noise images are a handful of tokens; this one exercises decode positions and expert
attention over many CoT rows with the same ids in every test.
"""

from pathlib import Path

import torch
from tokenizers import Tokenizer

from models.experimental.alpamayo2_edge.common.config import Alpamayo2EdgeConfig

DRIVING_COT_TEXT = (
    "The ego vehicle keeps its lane and continues straight at a steady speed, since the road ahead is clear and "
    "no other agents are close. "
)
DRIVING_COT_TEXT_TOKENS = 127


def make_forced_cot(tokens: torch.Tensor, anchor: int) -> torch.Tensor:
    """[T] ids -> a teacher-forcing CoT that ends at its first anchor (appended if there is none)."""
    tokens = tokens.long().reshape(-1)
    hits = (tokens == anchor).nonzero()
    if len(hits):
        return tokens[: int(hits[0]) + 1]
    return torch.cat([tokens, torch.tensor([anchor])])


def driving_text_cot(cfg: Alpamayo2EdgeConfig, text_tokens: int = DRIVING_COT_TEXT_TOKENS) -> torch.Tensor:
    """[text_tokens + 1] ids: the first `text_tokens` tokens of the repeated driving text, then the anchor."""
    tokenizer = Tokenizer.from_file(str(Path(cfg.model_dir) / "tokenizer.json"))
    per_repeat = len(tokenizer.encode(DRIVING_COT_TEXT, add_special_tokens=False).ids)
    text = DRIVING_COT_TEXT * (text_tokens // per_repeat + 2)
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:text_tokens]
    return make_forced_cot(torch.tensor(ids, dtype=torch.int64), cfg.tokens.future_start)
