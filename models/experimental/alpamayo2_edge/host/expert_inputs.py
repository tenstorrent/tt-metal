# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The action expert's host-side inputs, shared by the PyTorch reference and the TTNN model: the flow's
times and noise, the Fourier frequencies, and the action tokens' positions, cache rows and mask.

The TTNN expert writes its action tokens' keys and values at the last ``n_waypoints`` rows of each
layer's cache, the same rows for every prompt so its trace is prompt-independent; the chain of thought
ends at a prompt-dependent row, so the mask, not the program, hides the rows between the two.
"""

import math

import torch

from models.experimental.alpamayo2_edge.config import ActionConfig


def flow_times(steps: int) -> torch.Tensor:
    """The Euler steps' start times and the end time, ``[steps + 1]`` float32 as upstream's ``linspace``:
    the step sizes are not exactly ``1 / steps``."""
    return torch.linspace(0.0, 1.0, steps + 1)


def flow_noise(config: ActionConfig, seed: int) -> torch.Tensor:
    """The flow's starting actions ``[n_waypoints, action_dim]``, standard normal from ``seed``."""
    return torch.randn(config.n_waypoints, config.action_dim, generator=torch.Generator().manual_seed(seed))


def fourier_freqs(dim: int, max_freq: float) -> torch.Tensor:
    """``dim // 2`` log-spaced frequencies in ``[1, max_freq]``, in turns per unit. The checkpoint does
    not hold them; upstream rebuilds them from the config."""
    return torch.logspace(0, math.log10(max_freq), steps=dim // 2)


def fourier_features(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """``x`` ``[...]`` -> ``[..., sin | cos]`` at ``freqs``, times sqrt(2)."""
    arg = x[..., None] * freqs * 2 * torch.pi
    return torch.cat([torch.sin(arg), torch.cos(arg)], -1) * math.sqrt(2)


def expert_positions(prefix_len: int, rope_delta: int, n: int) -> torch.Tensor:
    """M-RoPE positions ``[3, n]`` of the action tokens: the positions the next ``n`` generated tokens
    after a ``prefix_len``-row cache would take."""
    return (torch.arange(n) + prefix_len + rope_delta).expand(3, n)


def expert_cache_start(cache_len: int, n_waypoints: int) -> int:
    """The first cache row of the action tokens' keys and values; the chain of thought must end at or
    before it."""
    return cache_len - n_waypoints


def expert_mask(prefix_len: int, cache_len: int, n_waypoints: int) -> torch.Tensor:
    """``[n_waypoints, cache_len]`` additive mask, bf16's lowest value where masked: the action tokens see
    the chain of thought's ``prefix_len`` cache rows and their own rows, nothing between."""
    start = expert_cache_start(cache_len, n_waypoints)
    if prefix_len > start:
        raise ValueError(f"a {prefix_len}-row chain of thought reaches the expert's cache rows at {start}")
    mask = torch.full((n_waypoints, cache_len), torch.finfo(torch.bfloat16).min)
    mask[:, :prefix_len] = 0
    mask[:, start:] = 0
    return mask
