# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch


def reference_bfp4(x: torch.Tensor) -> torch.Tensor:
    """Frozen bfp_round with three magnitude bits and ties to even."""
    groups = x.float().reshape(-1, 16)
    peak = groups.abs().amax(dim=1, keepdim=True)
    _, exponent = torch.frexp(peak)
    step = torch.ldexp(torch.ones_like(peak), exponent.clamp_min(-120) - 3)
    decoded = (groups / step).round().clamp(-7, 7) * step
    return decoded.masked_fill(peak < 2**-126, 0).view_as(x).bfloat16()
