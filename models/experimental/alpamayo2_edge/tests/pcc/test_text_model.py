# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tests.common import assert_pcc
from models.experimental.alpamayo2_edge.tests.text_common import (
    MODEL_PCC,
    cache_index,
    cache_len,
    lm_head_state_dict,
    mode_rows,
    prompt,
    reference_embeddings,
    reference_lm,
    text_config,
    text_state_dict,
    to_device,
)
from models.experimental.alpamayo2_edge.tt.model_config import TILE
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import PREFILL_MEMORY_CONFIG, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.rope import DecodeRope, prefill_cos_sin


def logits_row(logits: ttnn.Tensor, row: int) -> torch.Tensor:
    return ttnn.to_torch(logits).reshape(TILE, -1)[row % TILE].float()


@torch.no_grad()
def test_text_model(device):
    """The prompt's last logits from prefill, then the next token's logits from decode."""
    config = text_config()
    ids, positions, prompt_len = prompt()
    hidden = reference_lm().model(reference_embeddings(), positions)
    expected = reference_lm().lm_head(hidden[prompt_len - 1 :])

    tt_model = TtLanguageModel(device, config, text_state_dict(), lm_head_state_dict(), cache_len(prompt_len))
    rows = prefill_rows(prompt_len)
    logits = tt_model.prefill(
        to_device(mode_rows(reference_embeddings(), "prefill"), device, PREFILL_MEMORY_CONFIG),
        *prefill_cos_sin(config, positions[:, :prompt_len], rows, device),
        prompt_len - 1,
    )
    assert_pcc(expected[0], logits_row(logits, prompt_len - 1), MODEL_PCC)

    rotary_position = int(positions[0, prompt_len])
    rope = DecodeRope(config, rotary_position + 1, device)
    token = ttnn.from_torch(
        torch.full((1, TILE), int(ids[prompt_len]), dtype=torch.int32), dtype=ttnn.uint32, device=device
    )
    logits = tt_model.decode(
        tt_model.embed(token),
        *rope.cos_sin(rope.position_tensor(rotary_position, device)),
        cache_index(prompt_len, device),
    )
    assert_pcc(expected[1], logits_row(logits, 0), MODEL_PCC)
