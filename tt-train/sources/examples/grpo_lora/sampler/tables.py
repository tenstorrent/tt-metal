# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The host side of the token draw: the temperatures, and the exponential table its kernel reads.

The draw works in fixed point. ``exp_table`` maps every bfloat16 logit in the range the kernel accepts to
``exp(logit / temperature)``, written in base two: a biased exponent in the top ten bits and a Q22 mantissa in
the low twenty-two. Q22 is also the scale the drawn log probability, in nats, comes back in.
"""

import torch

TRAIN, HELDOUT = 1.0, 0.6  # held-out evaluation keeps the temperature of the earlier runs
FRACTION = 22  # fractional bits of a table entry and of the sampled log probability


def exp_table(temperature):
    """exp(logit / temperature) of every bfloat16 of magnitude 2**-31 up to 2**17, both signs, in 24 pages."""
    magnitude = torch.arange(0x3000, 0x4800, dtype=torch.int16).view(torch.bfloat16).double()
    log2 = torch.cat((magnitude, -magnitude)) / temperature / torch.log(torch.tensor(2.0, dtype=torch.double))
    exponent = log2.floor()
    code = (exponent + 512) * (1 << FRACTION) + ((log2 - exponent).exp2() - 1).mul(1 << FRACTION).floor()
    return torch.where((exponent >= -511) & (exponent < 512), code, 0).to(torch.uint32).reshape(24, 512)
