# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline BFP4_B rounding experiment for the two Flash routed projections."""

import math

import numpy as np
import torch
from numba import njit, prange


def dominant_input(down):
    """Leading left singular vector of the common latent projection, independent of the prompt."""
    down = down.float()
    # This decomposition is shared by the 512 experts in one layer.
    _, basis = torch.linalg.eigh((down @ down.T).double())
    return basis[:, -1].float().contiguous()


@njit(parallel=True)
def _round_groups(w, rounded, steps):
    # The shared loader transposes [out, in] before tilizing. One BFP4_B
    # exponent covers 16 outputs at a given input. Process a group at a
    # time to avoid materializing two more full FP32 expert matrices.
    rows, width = w.shape
    for block in prange(rows // 16):
        first = 16 * block
        for col in range(width):
            peak = np.float32(0)
            for lane in range(16):
                peak = max(peak, abs(w[first + lane, col]))
            if peak == 0:
                steps[block, 0, col] = np.finfo(np.float32).tiny
                for lane in range(16):
                    rounded[first + lane, col] = 0
                continue
            # frexp counts one more exponent bit than floor(log2(peak)).
            _, exponent = math.frexp(peak)
            step = np.float32(math.ldexp(1.0, max(-126, exponent - 3)))
            inverse = np.float32(1) / step
            normal = np.float32(0)
            fine = np.float32(0)
            for lane in range(16):
                x = abs(w[first + lane, col]) * inverse
                error = min(np.rint(x), np.float32(7)) - x
                clipped = min(np.rint(x + x), np.float32(7)) * np.float32(0.5) - x
                normal += error * error
                fine += clipped * clipped
            # Only clip the outliers when the other lanes gain more.
            if fine < normal:
                step *= np.float32(0.5)
                inverse *= np.float32(2)
            steps[block, 0, col] = step
            for lane in range(16):
                code = np.rint(w[first + lane, col] * inverse)
                rounded[first + lane, col] = min(np.float32(7), max(np.float32(-7), code)) * step


def _closest_grid(w):
    rows, width = w.shape
    if rows % 16 or w.dtype != torch.float32 or w.device.type != "cpu":
        raise ValueError("Expected CPU FP32 weights with complete 16-output groups")
    rounded = torch.empty_like(w, memory_format=torch.contiguous_format)
    steps = w.new_empty(rows // 16, 1, width)
    _round_groups(w.detach().numpy(), rounded.numpy(), steps.numpy())
    return rounded.reshape(rows // 16, 16, width), steps


@njit(parallel=True)
def _flip_ties(w, q, steps, direction, target):
    # On exact ties either code has the same per-weight error. Choose the
    # prefix of positive corrections closest to the target in each row.
    for row in prange(w.shape[0]):
        total = np.float64(0)
        sign = np.sign(target[row])
        for col in range(w.shape[1]):
            delta = np.float32(2) * (w[row, col] - q[row, col])
            progress = delta * direction[col] * sign
            step = steps[row // 16, 0, col]
            if progress <= 0 or abs(delta) != step or abs(q[row, col] + delta) > np.float32(7) * step:
                continue
            total += progress
            if np.float32(total) - np.float32(0.5) * progress >= abs(target[row]):
                break
            q[row, col] += delta


def _resolve_ties(w, rounded, step, direction):
    q = rounded.reshape_as(w).clone()
    target = (w - q) @ direction
    _flip_ties(w.detach().numpy(), q.numpy(), step.numpy(), direction.detach().numpy(), target.detach().numpy())
    return q


@torch.inference_mode()
def round_projection(weight, direction=None):
    """Return values for the existing BFP4_B packer. Supply a direction for W1 only."""
    if weight.ndim != 2 or weight.shape[0] % 16 or not weight.numel() or not weight.is_floating_point():
        raise ValueError("Expected floating point [output, input] weights with complete 16-output groups")
    if not torch.isfinite(weight).all():
        raise ValueError("Nonfinite routed projection")
    w = weight.float()
    rounded, step = _closest_grid(w)
    if direction is None:
        return rounded.reshape_as(w).to(weight.dtype)
    if direction.shape != (w.shape[1],) or not torch.isfinite(direction).all():
        raise ValueError("Expected a finite latent direction per input coordinate")
    return _resolve_ties(w, rounded, step, direction.float()).to(weight.dtype)


class RoundedExperts:
    """Adapt the unmodified checkpoint source to the same weight API as the storage control."""

    def __init__(self, layer):
        self.source = layer["experts"]
        self.direction = dominant_input(layer["routed_expert_down_proj.weight"])

    def weight(self, expert, projection):
        if projection not in ("w1", "w2"):
            raise ValueError("Expected a routed W1 or W2 matrix")
        direction = self.direction if projection == "w1" else None
        return round_projection(self.source.weight(expert, projection), direction)
