# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-only conversion for Blaze’s standard transposed BFP4_B packer."""

from functools import cached_property

import numpy as np
import torch

ROUTED_CONVERSION = "projected-v1"


def dominant_input(down):
    """Leading left singular vector of the common latent projection, independent of the prompt."""
    down = down.float()
    # All experts in a latent layer share this direction.
    _, basis = torch.linalg.eigh((down @ down.T).double())
    return basis[:, -1].float().contiguous()


def _closest_grid(w):
    rows, width = w.shape
    if rows % 16 or w.dtype != torch.float32 or w.device.type != "cpu":
        raise ValueError("Expected CPU FP32 weights with complete 16-output groups")
    # Transposing for the shared packer puts 16 outputs in each exponent group.
    group = w.reshape(rows // 16, 16, width)
    peak = group.abs().amax(1, keepdim=True)
    step = torch.exp2(torch.frexp(peak).exponent.float() - 3)
    step.masked_fill_(peak == 0, 0).clamp_min_(torch.finfo(w.dtype).tiny)
    scaled = group / step
    coarse = scaled.round().clamp_(-7, 7)
    fine = (scaled * 2).round_().clamp_(-7, 7).mul_(0.5)
    # Clip an outlier only when the remaining lanes more than make up the error.
    use_fine = (fine - scaled).square_().sum(1, True) < (coarse - scaled).square_().sum(1, True)
    return torch.where(use_fine, fine, coarse).mul_(step), torch.where(use_fine, step / 2, step)


def _balance_ties(w, q, step, direction):
    # Each row is independent. Scan columns in order so each tie sees the
    # residual left by the previous one, including after a rejected change.
    diff = w - q
    residual = (diff @ direction).numpy()
    delta = diff.mul_(2).view(-1, 16, q.shape[1])
    valid = (delta.abs() == step) & ((q.view_as(delta) + delta).abs() <= 7 * step)
    changes = delta.masked_fill_(~valid, 0).view_as(q).T.contiguous().numpy()
    for change, component in zip(changes, direction.numpy(), strict=True):
        correction = change * component
        change[correction * (residual - 0.5 * correction) <= 0] = 0
        residual -= change * component
    q.add_(torch.from_numpy(changes.T))


@torch.inference_mode()
def project_bfp4(weight, direction):
    """Choose nearest codes while reducing error along the latent projection's leading direction."""
    if weight.ndim != 2 or not weight.numel() or weight.shape[0] % 16 or not weight.is_floating_point():
        raise ValueError("Expected floating point [output, input] weights with complete 16-output groups")
    if direction.shape != (weight.shape[1],) or not direction.is_floating_point():
        raise ValueError("Expected a latent direction per input coordinate")
    if not torch.isfinite(weight).all() or not torch.isfinite(direction).all():
        raise ValueError("Nonfinite expert weight or latent direction")
    w, axis = weight.detach().float().contiguous(), direction.detach().float().contiguous()
    q, step = _closest_grid(w)
    q = q.reshape_as(w)
    _balance_ties(w, q, step, axis)
    return q.to(weight.dtype)


@torch.inference_mode()
def round_projection(weight):
    if weight.ndim != 2 or not weight.is_floating_point() or not weight.numel():
        raise ValueError("Expected a floating point routed matrix")
    if not torch.isfinite(weight).all():
        raise ValueError("Nonfinite expert weight")
    return _closest_grid(weight.float())[0].reshape_as(weight).to(weight.dtype)


def expert_placement(gate, chips):
    """Spread experts with similar router rows across equal-capacity chips.

    The largest positive cosines identify pairs likely to activate together. Use
    the eighth power so many weak matches do not dominate a close match. This
    is checkpoint-only, with stable checkpoint and chip order for equal costs.
    """
    if gate.ndim != 2 or not gate.numel() or chips <= 0 or len(gate) % chips:
        raise ValueError("Expected a gate matrix with the same number of experts per chip")
    rows = torch.nn.functional.normalize(gate.detach().float(), dim=1)
    similarity = rows @ rows.T
    similarity.fill_diagonal_(0)
    costs = np.maximum(similarity.numpy(), 0) ** 8
    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite expert similarity")
    capacity = len(gate) // chips
    placement = np.empty((chips, capacity), dtype=np.int64)
    used = np.zeros(chips, dtype=np.int32)
    score = np.zeros((chips, len(gate)))
    for expert in np.argsort(-costs.max(axis=1), kind="stable"):
        chip = np.argmin(np.where(used < capacity, score[:, expert], np.inf))
        placement[chip, used[chip]] = expert
        used[chip] += 1
        score[chip] += costs[expert]
    return torch.from_numpy(placement.ravel())


class CheckpointExperts:
    """Project each up/down matrix on demand. Only the shared input direction stays resident."""

    def __init__(self, source, latent_down):
        self.source = source
        self.down = latent_down

    @cached_property
    def direction(self):
        return dominant_input(self.down)

    def weight(self, expert, projection):
        if projection not in ("w1", "w2") or not 0 <= expert < self.source.n:
            raise ValueError("Expected a valid routed expert and projection")
        weight = self.source.weight(expert, projection)
        return project_bfp4(weight, self.direction) if projection == "w1" else round_projection(weight)
