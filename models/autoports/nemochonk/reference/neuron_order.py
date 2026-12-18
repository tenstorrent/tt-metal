# SPDX-License-Identifier: Apache-2.0
"""Weight-only permutations within contiguous TP4 shared hidden shards."""

import torch


def neuron_order(up, down, mode):
    assert up.shape == (4096, 3072) and down.shape == (3072, 4096)
    if mode == "original":
        return torch.arange(4096)
    if mode == "amax":
        scale = up.abs().amax(1)
    elif mode == "norm":
        scale = up.norm(dim=1)
    elif mode == "weighted":
        scale = up.norm(dim=1) ** 2 * down.norm(dim=0)
    elif mode == "relative":
        scale = up.norm(dim=1) / down.norm(dim=0).clamp_min(1e-20)
    else:
        raise ValueError(mode)
    local = torch.argsort(scale.reshape(4, 1024), stable=True)
    return (local + torch.arange(4)[:, None] * 1024).reshape(-1)


def fine_round(weight):
    """Use the smaller face exponent only if it reduces total squared error."""
    block = weight.view(-1, 16, weight.shape[-1])
    step = torch.exp2(torch.frexp(block.abs().amax(1, keepdim=True))[1].float() - 8)
    x = block / step
    a = x.round().clamp_(-127, 127)
    b = (x * 0.5).round_().clamp_(-127, 127).mul_(2)
    use_fine = (x - a).square_().sum(1, keepdim=True) < (x - b).square_().sum(1, keepdim=True)
    return torch.where(use_fine, a, b).mul_(step).flatten(0, 1)
