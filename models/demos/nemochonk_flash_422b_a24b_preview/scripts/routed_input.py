# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-only controls for error introduced by the common projection and dispatch."""

import torch

from .routed_conversion import _terms
from .routed_rounding import _closest_grid, dominant_input, round_projection


def _correct_direction(target, direction):
    """Use at most three one-code moves per W1 row on the existing correction grid."""
    first = round_projection(target)
    second, step = _closest_grid((target - first).contiguous())
    second = second.view_as(target)
    step = step.expand(-1, 16, -1).reshape_as(target)
    error = (target - first - second) @ direction
    change = step * direction
    for _ in range(3):
        sign = (error[:, None] * change).sign()
        trial = second + step * sign
        remaining = (error[:, None] - change * sign).abs()
        remaining[trial.abs() > 7 * step] = torch.inf
        best, columns = remaining.min(dim=-1)
        rows = torch.where(best < error.abs())[0]
        cols = columns[rows]
        second[rows, cols] = trial[rows, cols]
        error[rows] -= change[rows, cols] * sign[rows, cols]
    return first, second


class InputTransform:
    """Factor a rank-one update into two existing matrices without using any token data.

    Keep 16 anchor channels a. Replace other channels o by o - v (bᵀ a).
    Adding (W_o v) bᵀ to W_a exactly compensates before rounding. Only those
    16 W1 columns require new values. The activation and W2 are unchanged.
    """

    def __init__(self, down):
        if (
            down.ndim != 2
            or down.shape[0] < 32
            or any(n == 0 or n % 32 for n in down.shape)
            or not down.is_floating_point()
            or not torch.isfinite(down).all()
        ):
            raise ValueError("Expected a finite tile-aligned latent projection")
        down = down.float()
        u = dominant_input(down)
        self.order = u.abs().argsort(stable=True)
        self.anchors = self.order[-16:]
        self.other = self.order[:-16].sort().values
        self.direction = u[self.anchors]
        self.v = u[self.other]
        self.b = self.direction / self.direction.square().sum()
        anchors = down[self.anchors]
        shifted = down[self.other] - self.v[:, None] * (self.b @ anchors)[None, :]
        self.down = torch.cat((shifted, anchors), dim=0)

    def anchor_weight(self, up):
        if up.ndim != 2 or up.shape[1] != self.order.numel() or not up.is_floating_point():
            raise ValueError("W1 must use every latent channel")
        w = up.float()
        return w[:, self.anchors] + (w[:, self.other] @ self.v)[:, None] * self.b[None, :]

    def terms(self, up):
        """Keep the two normal W1 terms on the other columns, even if the channel order changes."""
        target = self.anchor_weight(up)
        other = _terms(up[:, self.other].contiguous(), 1, self.other.numel())
        anchors = _correct_direction(target, self.direction)
        return tuple(torch.cat((a.float(), b), dim=1) for a, b in zip(other, anchors, strict=True))


class InputExperts:
    """Feed the original reference expert loop one converted pair at a time."""

    def __init__(self, source, transform=None):
        self.source = source
        self.transform = transform

    def weight(self, expert, projection):
        w = self.source.weight(expert, projection)
        if self.transform is not None and projection == "w1":
            first, second = self.transform.terms(w)
        else:
            first, second = _terms(w, 1, w.shape[1])
        return first.float() + second.float()
