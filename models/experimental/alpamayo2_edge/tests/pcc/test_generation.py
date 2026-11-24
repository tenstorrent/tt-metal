# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The full model from camera frames to logits: prefill, then the traced decode, against the reference.

As in the TT-Transformers model test (``models/ttt_compat/tests/test_model.py``), the decode is
teacher-forced: both models decode the reference's greedy tokens, so every step's logits
compare. The run decodes a fixed number of tokens, past the chain of thought's end if it ends,
so the trace replays many times, and then compares every cached key and value. Two prompts run
in a row through one model, so the second prefill releases the first prompt's trace and its
decode captures a new one.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.alpamayo2_edge.host.generation import mask_logits
from models.experimental.alpamayo2_edge.reference.model import VisionLanguageModel
from models.experimental.alpamayo2_edge.tests.common import (
    MODEL_PCC,
    NAV_TEXT,
    assert_pcc,
    driving_prompt,
    prompt_config,
    reference_model,
    text_config,
    vision_config,
)
from models.experimental.alpamayo2_edge.tt.model import TtVisionLanguageModel
from models.experimental.alpamayo2_edge.weights import load_tokenizer

# The first step compiles the decode, the second captures the trace, the rest replay it.
DECODE_STEPS = 32
SECOND_NAV_TEXT = "Turn left at the next intersection."
# Share of steps whose most likely allowed token is the reference's.
TOP1_MATCH = 0.9


def top_token(logits: torch.Tensor) -> int:
    return int(mask_logits(logits, prompt_config()).argmax())


def greedy(reference: VisionLanguageModel, prompt, steps: int) -> tuple[list[int], list[torch.Tensor]]:
    """``steps`` greedy tokens after ``prompt`` and the ``steps + 1`` logits around them."""
    logits = [reference.prefill(prompt)]
    tokens = []
    for _ in range(steps):
        tokens.append(top_token(logits[-1]))
        logits.append(reference.decode(tokens[-1]))
    return tokens, logits


@torch.no_grad()
# Headroom for the decode step's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 64 << 20}], indirect=True)
def test_generation(device):
    reference = reference_model()
    with TtVisionLanguageModel.from_checkpoint(device, vision_config(), text_config()) as tt_model:
        for nav_text in (NAV_TEXT, SECOND_NAV_TEXT):
            prompt = driving_prompt(nav_text)
            tokens, expected = greedy(reference, prompt, DECODE_STEPS)
            logger.info(f"{nav_text!r}: reference tokens {load_tokenizer().decode(tokens)!r}")
            actual = [tt_model.prefill(prompt)] + [tt_model.decode(token) for token in tokens]

            for step, (reference_logits, logits) in enumerate(zip(expected, actual)):
                logger.info(f"step {step}")
                assert_pcc(reference_logits, logits, MODEL_PCC)
            matches = sum(top_token(logits) == top_token(ref) for ref, logits in zip(expected, actual))
            logger.info(f"top-1 match {matches}/{len(expected)}")
            assert matches >= TOP1_MATCH * len(expected)

            rows = len(prompt) + DECODE_STEPS
            for layer, cache in enumerate(tt_model.language_model.caches):
                for name, tt_rows, reference_rows in (
                    ("keys", cache.keys, reference.cache.keys[layer]),
                    ("values", cache.values, reference.cache.values[layer]),
                ):
                    logger.info(f"layer {layer} {name}")
                    assert_pcc(reference_rows, ttnn.to_torch(tt_rows)[0, :, :rows].float(), MODEL_PCC)
