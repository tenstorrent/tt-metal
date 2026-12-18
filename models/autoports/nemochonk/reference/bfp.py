# SPDX-License-Identifier: Apache-2.0
"""Approximate BFP8_B weight rounding for CPU sensitivity studies."""

import torch


def rounded(weight):
    # The streamed matrix is transposed. Each face row shares one exponent
    # across 16 output channels for a single input channel. The seven-bit
    # magnitude is rounded to nearest even and saturated at 127.
    group = weight.view(-1, 16, weight.shape[-1])
    exponent = torch.frexp(group.abs().amax(1, keepdim=True))[1]
    step = torch.exp2(exponent.float() - 7)
    return (group / step).round_().clamp_(-127, 127).mul_(step).flatten(0, 1)
