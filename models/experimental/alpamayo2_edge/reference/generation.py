# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Chain-of-thought generation on the host, shared by the PyTorch reference and the TTNN model.

Follows ``Alpamayo2Edge.sample_trajectories_from_data`` in NVlabs ``alpamayo2-edge``: the
logits never pick a trajectory code or end-of-text, so the chain of thought ends only at
``<|traj_future_start|>``, which hands over to the trajectory expert. That token is decoded
too, so the cache the expert reads ends with it. Sampling uses the upstream temperature and
nucleus (top-p) settings, as the HF warpers apply them.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from models.experimental.alpamayo2_edge.config import PromptConfig

TEMPERATURE = 0.6
TOP_P = 0.98
MAX_NEW_TOKENS = 256


@dataclass
class Generation:
    tokens: list[int]
    logits: list[torch.Tensor]  # float32 [vocab] that each token was drawn from
    # The chain of thought reached the trajectory expert's start token.
    finished: bool


def mask_logits(logits: torch.Tensor, config: PromptConfig) -> torch.Tensor:
    """``logits`` with trajectory codes and end-of-text excluded."""
    logits = logits.clone()
    logits[config.history_id0 : config.history_id0 + config.history_vocab_size] = -torch.inf
    logits[config.future_id0 : config.future_id0 + config.future_vocab_size] = -torch.inf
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
    scores = mask_logits(logits.float(), config)
    if temperature == 0:
        return int(scores.argmax())
    scores = scores / temperature
    # Smallest set of the most likely tokens whose probability reaches top_p, at least one token.
    ascending, order = torch.sort(scores)
    drop = ascending.softmax(-1).cumsum(-1) <= 1 - top_p
    drop[-1] = False
    scores[order[drop]] = -torch.inf
    return int(torch.multinomial(scores.softmax(-1), 1, generator=generator))


def generate(
    first_logits: torch.Tensor,
    decode: Callable[[int, int], torch.Tensor],
    prompt_len: int,
    config: PromptConfig,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    seed: int = 0,
    forced_tokens: list[int] | None = None,
) -> Generation:
    """Draws tokens after a prefilled prompt until the expert's start token or ``max_new_tokens``.

    ``first_logits`` are the prompt's last; ``decode(token, cache_index)`` writes the token to
    the cache at that index and returns the logits that follow it. Every drawn token is
    decoded, so the cache holds the prompt and all of them. ``forced_tokens`` replaces the
    drawn tokens (teacher forcing), and the run takes all of them.
    """
    generator = torch.Generator().manual_seed(seed)
    tokens, all_logits, logits = [], [], first_logits
    steps = len(forced_tokens) if forced_tokens is not None else max_new_tokens
    for step in range(steps):
        if forced_tokens is not None:
            token = forced_tokens[step]
        else:
            token = sample(logits, config, generator, temperature, top_p)
        tokens.append(token)
        all_logits.append(logits)
        logits = decode(token, prompt_len + step)
        if forced_tokens is None and token == config.future_start_id:
            break
    return Generation(tokens=tokens, logits=all_logits, finished=config.future_start_id in tokens)
