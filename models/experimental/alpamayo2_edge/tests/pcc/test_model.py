# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The full model from camera frames to logits: prefill, then the traced decode, against the reference.

As in the TT-Transformers model test (``models/ttt_compat/tests/test_model.py``), the decode is
teacher-forced: both models decode the reference's greedy tokens, so every step's logits
compare. The run decodes a fixed number of tokens, on past the chain of thought's end, so the
trace replays many times, and then compares every cached key and value.

Two prompts run in a row through one model, so the second prefill releases the first prompt's
trace and its decode captures a new one.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.experimental.alpamayo2_edge.host.generation import mask_logits
from models.experimental.alpamayo2_edge.reference.model import VisionLanguageModel
from models.experimental.alpamayo2_edge.tests.common import (
    LOGITS_PCC,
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
# Gates are the full-depth measurements less a margin. Logits up to the chain of thought's end
# (``<|traj_future_start|>``, a few steps in) measure 0.9985 or more and take ``LOGITS_PCC``. After
# it the reference keeps writing text upstream never generates; those steps measure 0.997 to
# 0.9998, except one step of the second prompt at 0.9865.
AFTER_COT_LOGITS_PCC = 0.98
# Cached keys and values compound every earlier layer and the tower's tokens in the image rows:
# keys measure at least 0.9975 and values at least 0.986, both lowest in the middle layers.
KV_KEYS_PCC = 0.99
KV_VALUES_PCC = 0.98
# Top-1 agreement measures 30 and 31 of 33 steps on the first two prompts, every miss a near-tie of
# the reference (logit margins 0.009 to 0.099); the gate is 0.05 below the lower. Every step's
# token is among the reference's top 5.
TOP1_MATCH = 0.86
TOP_K = 5


def top_token(logits: torch.Tensor) -> int:
    return int(mask_logits(logits, prompt_config()).argmax())


def check_tokens(expected: list[torch.Tensor], actual: list[torch.Tensor]):
    """Top-1 agreement over the steps, and the TTNN model's top token among the reference's top ``TOP_K``."""
    matches = 0
    for step, (reference_logits, logits) in enumerate(zip(expected, actual)):
        reference_top = mask_logits(reference_logits, prompt_config()).topk(TOP_K)
        token = top_token(logits)
        if token == int(reference_top.indices[0]):
            matches += 1
            continue
        margin = float(reference_top.values[0] - reference_top.values[1])
        logger.info(
            f"step {step}: top token {token}, reference {int(reference_top.indices[0])}, reference margin {margin:.3f}"
        )
        assert (
            token in reference_top.indices.tolist()
        ), f"step {step}: token {token} outside the reference's top {TOP_K}"
    logger.info(f"top-1 match {matches}/{len(expected)}")
    assert matches >= TOP1_MATCH * len(expected)


def check_kv_cache(tt_model: TtVisionLanguageModel, reference: VisionLanguageModel, rows: int):
    """Every layer's cached keys and values for the first ``rows`` cache rows; all are logged before the
    one closest to its gate is checked."""
    worst = []
    for layer, cache in enumerate(tt_model.language_model.caches):
        for name, tt_rows, reference_rows in (
            ("keys", cache.keys, reference.cache.keys[layer]),
            ("values", cache.values, reference.cache.values[layer]),
        ):
            gate = KV_KEYS_PCC if name == "keys" else KV_VALUES_PCC
            _, pcc = comp_pcc(reference_rows, ttnn.to_torch(tt_rows)[0, :, :rows].float(), gate)
            logger.info(f"layer {layer} {name}: PCC {pcc} (required {gate})")
            worst.append((float(pcc) - gate, float(pcc), gate, f"layer {layer} {name}"))
    _, pcc, gate, where = min(worst)
    assert pcc >= gate, f"{where}: PCC {pcc} below {gate}"


def greedy(reference: VisionLanguageModel, prompt, steps: int) -> tuple[list[int], list[torch.Tensor]]:
    """``steps`` greedy tokens after ``prompt`` and the ``steps + 1`` logits around them."""
    logits = [reference.prefill(prompt)]
    tokens = []
    for _ in range(steps):
        tokens.append(top_token(logits[-1]))
        logits.append(reference.decode(tokens[-1]))
    return tokens, logits


def check_logits(expected: list[torch.Tensor], actual: list[torch.Tensor], tokens: list[int]):
    """Steps up to the chain of thought's end at ``LOGITS_PCC``, later ones at ``AFTER_COT_LOGITS_PCC``."""
    anchor = prompt_config().future_start_id
    cot_end = tokens.index(anchor) if anchor in tokens else len(tokens)
    for step, (reference_logits, logits) in enumerate(zip(expected, actual)):
        logger.info(f"step {step}")
        assert_pcc(reference_logits, logits, LOGITS_PCC if step <= cot_end else AFTER_COT_LOGITS_PCC)


@torch.no_grad()
# The float32 reference on the host takes most of it at full depth.
@pytest.mark.timeout(900)
# Headroom for the decode step's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 64 << 20}], indirect=True)
def test_model(device):
    reference = reference_model()
    with TtVisionLanguageModel.from_checkpoint(device, vision_config(), text_config()) as tt_model:
        for nav_text in (NAV_TEXT, SECOND_NAV_TEXT):
            prompt = driving_prompt(nav_text)
            tokens, expected = greedy(reference, prompt, DECODE_STEPS)
            logger.info(f"{nav_text!r}: reference tokens {load_tokenizer().decode(tokens)!r}")
            actual = [tt_model.prefill(prompt)] + [tt_model.decode(token) for token in tokens]

            check_logits(expected, actual, tokens)
            check_tokens(expected, actual)
            check_kv_cache(tt_model, reference, len(prompt) + DECODE_STEPS)
