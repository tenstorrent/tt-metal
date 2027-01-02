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


def driving_text_cot(cfg: Alpamayo2EdgeConfig) -> torch.Tensor:
    """[DRIVING_COT_TEXT_TOKENS + 1] ids: the first tokens of the repeated driving text, then the anchor."""
    tokenizer = Tokenizer.from_file(str(Path(cfg.model_dir) / "tokenizer.json"))
    per_repeat = len(tokenizer.encode(DRIVING_COT_TEXT, add_special_tokens=False).ids)
    text = DRIVING_COT_TEXT * (DRIVING_COT_TEXT_TOKENS // per_repeat + 2)
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:DRIVING_COT_TEXT_TOKENS]
    return torch.tensor([*ids, cfg.tokens.future_start], dtype=torch.int64)
