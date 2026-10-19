# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen38FlashNextGenerator.generate on the host: EOS early stop and trimming, with a scripted stand-in model."""

import torch

from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

VOCAB = 16
IM_END, ENDOFTEXT = 14, 15  # stand-ins for <|im_end|> and <|endoftext|>


class ScriptedModel:
    """Greedy-decodes scripts[r] on row r: prefill returns token 0, each decode the next one (the last one repeats)."""

    def __init__(self, scripts):
        self.rows = len(scripts)
        self.scripts = scripts
        self.decodes = 0

    def _logits(self, step):
        out = torch.zeros(self.rows, VOCAB)
        for r, script in enumerate(self.scripts):
            out[r, script[min(step, len(script) - 1)]] = 1.0
        return out

    def prefill(self, tokens):
        self.decodes = 0
        return self._logits(0)

    def decode(self, tokens):
        self.decodes += 1
        return self._logits(self.decodes)


def _generate(scripts, max_new_tokens, **kwargs):
    model = ScriptedModel(scripts)
    generator = Qwen38FlashNextGenerator(model, eos_token_ids=(IM_END, ENDOFTEXT))
    result = generator.generate(torch.zeros(model.rows, 128, dtype=torch.long), max_new_tokens, **kwargs)
    return model, result


def test_generate_stops_once_every_row_reached_eos():
    model, result = _generate([[1, 2, IM_END, 3, 4], [5, 6, 7, ENDOFTEXT, 8]], max_new_tokens=10)
    # Row 1 ends on its 4th token: 4 tokens, 3 decode steps, no more.
    assert result.tokens.tolist() == [[1, 2, IM_END, IM_END], [5, 6, 7, ENDOFTEXT]]
    assert model.decodes == result.decode_steps == 3
    assert result.finished == [True, True]
    assert [result.row(0), result.row(1)] == [[1, 2], [5, 6, 7]]


def test_generate_runs_to_max_while_a_row_is_running():
    model, result = _generate([[1, IM_END], [2, 3, 4, 5, 6, 7]], max_new_tokens=5)
    assert result.tokens.tolist() == [[1, IM_END, IM_END, IM_END, IM_END], [2, 3, 4, 5, 6]]
    assert model.decodes == result.decode_steps == 4
    assert result.finished == [True, False]
    assert [result.row(0), result.row(1)] == [[1], [2, 3, 4, 5, 6]]
