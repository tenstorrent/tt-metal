# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch


def rotated_tail(x: torch.Tensor, positions: torch.Tensor, compressed: bool, inverse: bool) -> torch.Tensor:
    # Frozen 554541d6bae ds41_ref.py yarn_freqs: correction bounds floor(15.45), ceil(24.71).
    # Evaluate the known interpolation weights directly, independent of the YaRN helpers.
    theta = 160000 if compressed else 10000
    frequencies = torch.pow(float(theta), torch.arange(32).float() / 32).reciprocal()
    if compressed:
        frequencies *= torch.tensor([1.0] * 16 + [1 - i * 15 / 160 for i in range(1, 10)] + [1 / 16] * 7)
    angles = torch.outer(positions.float(), frequencies)
    rotation = torch.polar(torch.ones_like(angles), -angles if inverse else angles)
    pairs = torch.view_as_complex(x[..., -64:].float().unflatten(-1, (32, 2)))
    return torch.view_as_real(pairs * rotation).flatten(-2)
