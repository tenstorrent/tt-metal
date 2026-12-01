# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
from tokenizers import Tokenizer

from models.experimental.alpamayo2_edge.tests.forced_cot import (
    DRIVING_COT_TEXT,
    DRIVING_COT_TEXT_TOKENS,
    driving_text_cot,
    make_forced_cot,
)


def test_driving_text_cot(cfg):
    cot = driving_text_cot(cfg)
    tok = cfg.tokens
    assert cot.dtype == torch.int64
    assert cot.shape == (DRIVING_COT_TEXT_TOKENS + 1,)
    assert int(cot[-1]) == tok.future_start
    text = cot[:-1]
    assert bool((text < tok.history_id0).all()), "trajectory or anchor token in the CoT text"
    assert not bool((text == tok.eos).any())
    tokenizer = Tokenizer.from_file(str(cfg.model_dir / "tokenizer.json"))
    decoded = tokenizer.decode(text.tolist(), skip_special_tokens=False)
    assert decoded.startswith(DRIVING_COT_TEXT + DRIVING_COT_TEXT)
    assert torch.equal(driving_text_cot(cfg), cot)


def test_make_forced_cot_ends_at_the_first_anchor():
    anchor = 9
    assert make_forced_cot(torch.tensor([1, 2, 9, 3, 9]), anchor).tolist() == [1, 2, 9]
    assert make_forced_cot(torch.tensor([1, 2]), anchor).tolist() == [1, 2, 9]
