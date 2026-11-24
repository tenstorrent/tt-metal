# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Chain-of-thought sampling and stopping, checked on the host with made-up logits."""

import torch

from models.experimental.alpamayo2_edge.host.generation import generate, mask_logits, sample
from models.experimental.alpamayo2_edge.tests.common import prompt_config, text_config

TEXT_TOKEN_ID = 1000


def logits_preferring(*tokens: int) -> torch.Tensor:
    """Logits that put ``tokens`` far ahead of the rest, the first one most."""
    logits = torch.zeros(text_config().vocab_size)
    for rank, token in enumerate(tokens):
        logits[token] = 100.0 - rank
    return logits


def banned_tokens() -> list[int]:
    config = prompt_config()
    return [
        config.history_first_id,
        config.history_first_id + config.history_vocab_size - 1,
        config.future_first_id,
        config.future_first_id + config.future_vocab_size - 1,
        config.eos_token_id,
    ]


def test_masks_trajectory_codes_and_end_of_text_but_not_the_hand_over():
    config = prompt_config()
    masked = mask_logits(torch.zeros(text_config().vocab_size), config)
    assert all(masked[token] == -torch.inf for token in banned_tokens())
    assert masked[config.history_first_id - 1] == 0 and masked[config.future_start_id] == 0
    assert int((masked == -torch.inf).sum()) == config.history_vocab_size + config.future_vocab_size + 1


def test_banned_tokens_are_never_drawn():
    generator = torch.Generator().manual_seed(0)
    logits = logits_preferring(*banned_tokens(), TEXT_TOKEN_ID)
    assert sample(logits, prompt_config(), generator, temperature=0) == TEXT_TOKEN_ID
    assert {sample(logits, prompt_config(), generator) for _ in range(100)} == {TEXT_TOKEN_ID}


def test_top_p_drops_the_unlikely_tail():
    """At temperature 1, a token holding less than 1 - top_p of the probability is never drawn."""
    logits = torch.full((text_config().vocab_size,), -torch.inf)
    logits[[TEXT_TOKEN_ID, TEXT_TOKEN_ID + 1, TEXT_TOKEN_ID + 2]] = torch.tensor([0.6, 0.39, 0.01]).log()
    generator = torch.Generator().manual_seed(0)
    drawn = {sample(logits, prompt_config(), generator, temperature=1.0, top_p=0.98) for _ in range(500)}
    assert drawn == {TEXT_TOKEN_ID, TEXT_TOKEN_ID + 1}


def test_stops_after_decoding_the_hand_over():
    config = prompt_config()
    decoded = []

    def decode(token):
        decoded.append(token)
        return logits_preferring(config.future_start_id if len(decoded) == 3 else TEXT_TOKEN_ID)

    generation = generate(logits_preferring(TEXT_TOKEN_ID), decode, config, max_new_tokens=10, temperature=0)
    assert generation.tokens == [TEXT_TOKEN_ID] * 3 + [config.future_start_id]
    assert decoded == generation.tokens and generation.finished
    assert len(generation.logits) == len(generation.tokens)


def test_stops_at_the_token_budget_unfinished():
    generation = generate(
        logits_preferring(TEXT_TOKEN_ID), lambda _: logits_preferring(TEXT_TOKEN_ID), prompt_config(), max_new_tokens=5
    )
    assert len(generation.tokens) == 5 and not generation.finished


def test_seed_fixes_the_draws():
    logits = torch.zeros(text_config().vocab_size)

    def run(seed):
        return generate(logits, lambda _: logits, prompt_config(), max_new_tokens=8, seed=seed).tokens

    assert run(0) == run(0) and run(0) != run(1)
