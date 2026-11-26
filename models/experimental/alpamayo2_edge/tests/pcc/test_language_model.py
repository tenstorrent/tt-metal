# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn

from models.experimental.alpamayo2_edge.host.generation import mask_logits
from models.experimental.alpamayo2_edge.tests.common import assert_pcc, prompt_config, text_config
from models.experimental.alpamayo2_edge.tests.text_common import (
    LOGITS_PCC,
    cache_index,
    cache_len,
    decode_token,
    lm_head_state_dict,
    mode_rows,
    prompt_and_next_token,
    reference_input_embeddings,
    reference_lm,
    decode_cos_sin,
    prompt_chunks,
    rows_to_device,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler, host_settings


@torch.no_grad()
def test_language_model(device):
    """The prompt's last logits from prefill, then the next token's logits from decode."""
    config = text_config()
    inputs = prompt_and_next_token()
    prompt_len = inputs.prompt_len
    hidden = reference_lm().model(reference_input_embeddings(), inputs.positions)
    expected = reference_lm().lm_head(hidden[prompt_len - 1 :])

    tt_model = TtLanguageModel(device, config, text_state_dict(), lm_head_state_dict(), cache_len(prompt_len))
    logits = tt_model.prefill(
        rows_to_device(mode_rows(reference_input_embeddings(), "prefill"), device, "prefill"),
        prompt_chunks(device, prompt_len),
        ttnn.to_device(TtLanguageModel.host_last_token_selector(prompt_len, prefill_rows(prompt_len)), device),
    )
    assert_pcc(expected[0], TtLanguageModel.logits_to_torch(logits), LOGITS_PCC)

    sampler = TtTokenSampler(device, prompt_config(), tt_model.vocab)
    for host, setting in zip(host_settings(0, 1.0), sampler.settings):
        ttnn.copy_host_to_device_tensor(host, setting)
    logits, token = tt_model.decode(
        tt_model.embed(decode_token(int(inputs.ids[prompt_len]), device), DECODE_MEMORY_CONFIG),
        *decode_cos_sin(device),
        cache_index(prompt_len, device),
        sampler,
    )
    logits = TtLanguageModel.logits_to_torch(logits)
    assert_pcc(expected[1], logits, LOGITS_PCC)
    # Temperature 0 draws the most likely allowed token, into the sampler's input of the next step.
    drawn = int(ttnn.to_torch(token).reshape(-1)[0])
    assert drawn == int(mask_logits(logits, prompt_config()).argmax())
    assert (ttnn.to_torch(sampler.token) == drawn).all()
