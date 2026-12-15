# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The language model's multimodal rotary tables (M-RoPE), shared by its prompt, its decoded tokens and the action
expert's tokens."""

import torch

from models.experimental.alpamayo2_edge.common.config import TextConfig


def mrope_cos_sin(config: TextConfig, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`cos`, `sin` [seq_len, head_dim] in fp32 for M-RoPE positions [3, seq_len].

    Frequency pair i takes the height position when i % 3 == 1 and the width position when i % 3 == 2, within the
    first 3 * section pairs; every other pair takes the temporal position.
    """
    dim = config.head_dim
    inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    freqs = position_ids[..., None].float() * inv_freq
    mixed = freqs[0].clone()
    for axis in (1, 2):
        pairs = slice(axis, 3 * config.mrope_section[axis], 3)
        mixed[..., pairs] = freqs[axis, ..., pairs]
    emb = torch.cat((mixed, mixed), dim=-1)
    return emb.cos(), emb.sin()
