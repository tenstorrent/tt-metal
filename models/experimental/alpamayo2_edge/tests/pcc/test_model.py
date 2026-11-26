# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The full model from camera frames to logits: prefill, then the traced decode, against the reference.

As in the TT-Transformers model test (``models/ttt_compat/tests/test_model.py``), the decode is
teacher-forced: both models decode the reference's greedy chain of thought, so every step's logits
compare, and then every cached key and value.

Two prompts with different frames and navigation text but one layout run in a row through one
model after a warm-up prefill: the first prompt captures the prefill and decode traces, the
second replays both on its own inputs, and nothing of the first prompt may leak into the
second's logits or cache.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.experimental.alpamayo2_edge.host.generation import mask_logits
from models.experimental.alpamayo2_edge.reference.model import VisionLanguageModel
from models.experimental.alpamayo2_edge.tests.common import (
    is_most_likely,
    NAV_TEXT,
    assert_pcc,
    driving_prompt,
    prompt_config,
    reference_model,
    text_config,
    vision_config,
)
from models.experimental.alpamayo2_edge.tests.text_common import LOGITS_PCC
from models.experimental.alpamayo2_edge.tt.model import TtVisionLanguageModel
from models.experimental.alpamayo2_edge.weights import load_tokenizer

# Bounds a chain of thought that does not end, as at reduced depth.
MAX_COT_TOKENS = 32
# Other frames at the same resolution, and another instruction.
SECOND_PROMPT = ("Turn left at the next intersection.", 1)
WARM_UP_SEED = 2
# Cached keys and values compound every earlier layer and the tower's tokens in the image rows; at
# full depth keys measure at least 0.9974 and values at least 0.986, lowest in the middle layers.
KV_KEYS_PCC = 0.99
KV_VALUES_PCC = 0.98


def top_token(logits: torch.Tensor) -> int:
    return int(mask_logits(logits, prompt_config()).argmax())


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


def greedy(reference: VisionLanguageModel, prompt) -> tuple[list[int], list[torch.Tensor]]:
    """The reference's greedy chain of thought after ``prompt``, to ``<|traj_future_start|>``, and the
    logits each token was drawn from; every token but the last is decoded."""
    logits, tokens = [reference.prefill(prompt)], []
    while True:
        tokens.append(top_token(logits[-1]))
        if tokens[-1] == prompt_config().future_start_id or len(tokens) == MAX_COT_TOKENS:
            return tokens, logits
        logits.append(reference.decode(tokens[-1]))


@torch.no_grad()
# The float32 reference on the host takes most of it at full depth.
@pytest.mark.timeout(900)
# Headroom for the prefill's and the decode step's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 256 << 20}], indirect=True)
def test_model(device):
    """Every step's logits at ``LOGITS_PCC``, with the reference's most likely allowed token."""
    reference = reference_model()
    with TtVisionLanguageModel.from_checkpoint(device, vision_config(), text_config()) as tt_model:
        # Compiles the prefill on frames neither prompt uses.
        tt_model.prefill(driving_prompt(NAV_TEXT, WARM_UP_SEED))
        for nav_text, seed in ((NAV_TEXT, 0), SECOND_PROMPT):
            prompt = driving_prompt(nav_text, seed)
            tokens, expected = greedy(reference, prompt)
            logger.info(f"{nav_text!r}: reference chain of thought {load_tokenizer().decode(tokens)!r}")
            first = tt_model.prefill(prompt)
            decoded = [tt_model.decode_and_draw(token) for token in tokens[:-1]]
            actual = [first] + [logits for logits, _ in decoded]

            for step, (reference_logits, logits) in enumerate(zip(expected, actual)):
                logger.info(f"step {step}")
                assert_pcc(reference_logits, logits, LOGITS_PCC)
                assert (
                    top_token(logits) == tokens[step]
                ), f"step {step}: token {top_token(logits)}, reference {tokens[step]}"
            for step, (logits, drawn) in enumerate(decoded, start=1):
                assert is_most_likely(logits, drawn), f"step {step}: drew {drawn}, most likely {top_token(logits)}"

            # Drawn at upstream's temperature and top-p after the greedy steps above: the same seed
            # repeats its chain of thought, and no draw is a trajectory code or end-of-text.
            sampled = [tt_model.generate(prompt, max_new_tokens=MAX_COT_TOKENS, seed=7).tokens for _ in range(2)]
            assert sampled[0] == sampled[1], f"seed 7 drew {sampled[0]}, then {sampled[1]}"
            allowed = mask_logits(torch.zeros(text_config().vocab_size), prompt_config()) == 0
            assert all(allowed[token] for token in sampled[0]), f"drew a masked token in {sampled[0]}"

            # The same chain of thought with every token after the first drawn on device and fed to
            # the next step there; generate decodes the last token too, past the rows checked.
            generated = tt_model.generate(prompt, max_new_tokens=MAX_COT_TOKENS, temperature=0)
            assert generated.tokens == tokens, f"generated {generated.tokens}, reference {tokens}"
            check_kv_cache(tt_model, reference, len(prompt) + len(tokens) - 1)
