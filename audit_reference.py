# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Path B host oracle. Sort BF16 scores directly, independently of the device histogram."""

import torch


def reference(scores, params, uniforms):
    """Draw in descending score order, breaking ties by ascending token ID."""
    if len(scores) != len(params) or len(params) != len(uniforms):
        raise ValueError("Supply one parameter tuple and one uniform per row")
    result = []
    for logits, (k, p, temperature, min_p), uniform in zip(scores, params, uniforms):
        p, temperature, min_p = torch.tensor([p, temperature, min_p], dtype=torch.float32).tolist()
        u = float(uniform)
        if not (0 <= u < 1 and 0 < p <= 1 and 0 <= min_p <= 1 and temperature >= 0):
            raise ValueError("Invalid sampling parameter or uniform")
        x = logits.double()
        maximum, winner = x.max(dim=0)
        if not torch.isfinite(maximum):
            raise ValueError("Expected finite scores or negative infinity with at least one valid token")
        if temperature == 0 or k == 1:
            result.append(int(winner))
            continue
        weights = torch.exp((x - maximum) / temperature)
        valid = torch.where(torch.isfinite(x) & (weights >= min_p))[0]
        # torch.where emits ascending IDs. The stable sort preserves that order for equal logits.
        ids = valid[torch.argsort(x[valid], descending=True, stable=True)]
        if 1 < k < len(ids):
            ids = ids[x[ids] >= x[ids[k - 1]]]
        cdf = weights[ids].cumsum(0)
        if p < 1:
            end = int(torch.searchsorted(cdf, cdf[-1] * p, right=False))
            cdf = cdf[: end + 1]
        index = int(torch.searchsorted(cdf, cdf[-1] * u, right=True))
        result.append(int(ids[index]))
    return torch.tensor(result, dtype=torch.int64)
