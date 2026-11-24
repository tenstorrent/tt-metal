# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tests.common import MODEL_PCC, assert_pcc, text_config
from models.experimental.alpamayo2_edge.tests.text_common import (
    cache_index,
    cache_len,
    decode_token,
    lm_head_state_dict,
    mode_rows,
    prompt_and_next_token,
    reference_input_embeddings,
    reference_lm,
    rope_position,
    rows_to_device,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel, logits_to_torch
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    PREFILL_MEMORY_CONFIG,
    prefill_rows,
)
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope, prefill_cos_sin


@torch.no_grad()
def test_text_model(device):
    """The prompt's last logits from prefill, then the next token's logits from decode."""
    config = text_config()
    inputs = prompt_and_next_token()
    prompt_len = inputs.prompt_len
    hidden = reference_lm().model(reference_input_embeddings(), inputs.positions)
    expected = reference_lm().lm_head(hidden[prompt_len - 1 :])

    tt_model = TtLanguageModel(device, config, text_state_dict(), lm_head_state_dict(), cache_len(prompt_len))
    logits, row = tt_model.prefill(
        rows_to_device(mode_rows(reference_input_embeddings(), "prefill"), device, PREFILL_MEMORY_CONFIG),
        *prefill_cos_sin(device, config, inputs.positions[:, :prompt_len], prefill_rows(prompt_len)),
        prompt_len,
    )
    assert_pcc(expected[0], logits_to_torch(logits, row), MODEL_PCC)

    rotary_position = int(inputs.positions[0, prompt_len])
    rope = TtDecodeRope(device, config, rotary_position + 1)
    logits = tt_model.decode(
        tt_model.embed(decode_token(int(inputs.ids[prompt_len]), device), DECODE_MEMORY_CONFIG),
        *rope.cos_sin(rope_position(rotary_position, device)),
        cache_index(prompt_len, device),
    )
    assert_pcc(expected[1], logits_to_torch(logits), MODEL_PCC)
