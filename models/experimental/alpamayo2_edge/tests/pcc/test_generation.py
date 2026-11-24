# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.reference.generation import generate, mask_logits
from models.experimental.alpamayo2_edge.reference.text import KVCache
from models.experimental.alpamayo2_edge.tests.common import assert_pcc
from models.experimental.alpamayo2_edge.tests.text_common import (
    MODEL_PCC,
    driving_prompt,
    lm_head_state_dict,
    prompt_config,
    reference_model,
    text_config,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tests.vision_common import (
    projector_state_dict,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.model import TtVisionLanguageModel
from models.experimental.alpamayo2_edge.weights import load_tokenizer

# Enough steps to replay the decode trace many times: the first step compiles, the second captures.
GENERATED_TOKENS = 32
# Share of steps whose most likely token is the reference's.
TOP1_MATCH = 0.9


@torch.no_grad()
# Headroom for the decode step's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 64 << 20}], indirect=True)
def test_generation(device):
    """Prefill of the driving prompt from its frames, then the traced decode, teacher-forced on the
    reference's greedy tokens so every step's logits compare against the reference's."""
    config = prompt_config()
    prompt = driving_prompt()
    reference = reference_model()
    cache = KVCache(text_config().num_hidden_layers)
    expected = generate(
        reference.prefill(prompt, cache),
        lambda token, _: reference.decode(token, cache, prompt.rope_delta),
        len(prompt),
        config,
        max_new_tokens=GENERATED_TOKENS,
        temperature=0,
    )
    logger.info(f"reference tokens: {load_tokenizer().decode(expected.tokens)!r}")

    tt_model = TtVisionLanguageModel(
        device,
        vision_config(),
        text_config(),
        visual_state_dict(),
        projector_state_dict(),
        text_state_dict(),
        lm_head_state_dict(),
    )
    try:
        actual = generate(tt_model.prefill(prompt), tt_model.decode, len(prompt), config, forced_tokens=expected.tokens)
    finally:
        tt_model.release()

    for step, (reference_logits, logits) in enumerate(zip(expected.logits, actual.logits)):
        logger.info(f"step {step}")
        assert_pcc(reference_logits, logits, MODEL_PCC)
    matches = sum(
        int(mask_logits(logits, config).argmax()) == token for logits, token in zip(actual.logits, expected.tokens)
    )
    logger.info(f"top-1 match {matches}/{len(expected.tokens)}")
    assert matches >= TOP1_MATCH * len(expected.tokens)
