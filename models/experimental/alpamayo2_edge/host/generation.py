# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Chain-of-thought generation on the host, for the PyTorch reference and the TTNN model's ``decode``.
The TTNN model's own ``generate`` draws on device with the same masking and settings.

Follows ``Alpamayo2Edge.sample_trajectories_from_data`` in NVlabs ``alpamayo2-edge``: the
logits never pick a trajectory code or end-of-text, so the chain of thought ends only at
``<|traj_future_start|>``, which hands over to the trajectory expert. That token is decoded
too, so the cache the expert reads ends with it. Tokens are drawn with upstream's
temperature and nucleus (top-p) settings, through the same HF warpers.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from transformers.generation.logits_process import TemperatureLogitsWarper, TopPLogitsWarper

from models.experimental.alpamayo2_edge.config import PromptConfig

TEMPERATURE = 0.6
TOP_P = 0.98
MAX_NEW_TOKENS = 256


@dataclass
class Generation:
    tokens: list[int]
    # float32 [vocab] that each token was drawn from; empty when they were drawn on device.
    logits: list[torch.Tensor]
    # The chain of thought reached the trajectory expert's start token.
    finished: bool


def mask_logits(logits: torch.Tensor, config: PromptConfig) -> torch.Tensor:
    """``logits`` ``[vocab]`` with trajectory codes and end-of-text excluded."""
    logits = logits.clone()
    logits[config.history_first_id : config.history_first_id + config.history_vocab_size] = -torch.inf
    logits[config.future_first_id : config.future_first_id + config.future_vocab_size] = -torch.inf
    # The hand-over token must stay drawable, or the chain of thought could not end.
    if config.eos_token_id != config.future_start_id:
        logits[config.eos_token_id] = -torch.inf
    return logits


def sample(
    logits: torch.Tensor,
    config: PromptConfig,
    generator: torch.Generator,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
) -> int:
    """One token from ``[vocab]`` logits; temperature 0 takes the most likely one."""
    scores = mask_logits(logits.float(), config)[None]
    if temperature == 0:
        return int(scores.argmax())
    scores = TopPLogitsWarper(top_p)(None, TemperatureLogitsWarper(temperature)(None, scores))
    return int(torch.multinomial(scores.softmax(-1), 1, generator=generator))


def generate(
    first_logits: torch.Tensor,
    decode: Callable[[int], torch.Tensor],
    config: PromptConfig,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    seed: int = 0,
) -> Generation:
    """Draws tokens after a prefilled prompt until the expert's start token or ``max_new_tokens``.

    ``first_logits`` are the prompt's last; ``decode(token)`` appends the token to the model's
    cache and returns the logits that follow it. Every drawn token is decoded, so the cache
    holds the prompt and all of them.
    """
    generator = torch.Generator().manual_seed(seed)
    tokens, all_logits, logits = [], [], first_logits
    while len(tokens) < max_new_tokens:
        token = sample(logits, config, generator, temperature, top_p)
        tokens.append(token)
        all_logits.append(logits)
        logits = decode(token)
        if token == config.future_start_id:
            break
    return Generation(tokens=tokens, logits=all_logits, finished=tokens[-1] == config.future_start_id)
