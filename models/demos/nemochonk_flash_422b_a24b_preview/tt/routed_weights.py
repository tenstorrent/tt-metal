# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-only conversion for Blaze’s standard transposed BFP4_B packer."""

import math
from functools import cached_property

import numpy as np
import torch
from numba import njit, prange

ROUTED_CONVERSION = "projected-v1"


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
def _balance_ties(w, q, step, direction, error):
    # A tie permits either adjacent integer at the same weight error. Keep
    # scanning after a rejected change. A later, smaller step can still help.
    for row in prange(w.shape[0]):
        residual = error[row]
        for col in range(w.shape[1]):
            change = np.float32(2) * (w[row, col] - q[row, col])
            unit = step[row // 16, 0, col]
            if abs(change) != unit or abs(q[row, col] + change) > np.float32(7) * unit:
                continue
            correction = change * direction[col]
            if correction * (residual - np.float32(0.5) * correction) > 0:
                q[row, col] += change
                residual -= correction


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
    residual = (w - q) @ axis
    _balance_ties(w.numpy(), q.numpy(), step.numpy(), axis.numpy(), residual.numpy())
    return q.to(weight.dtype)


@torch.inference_mode()
def round_projection(weight):
    if weight.ndim != 2 or not weight.is_floating_point() or not weight.numel():
        raise ValueError("Expected a floating point routed matrix")
    if not torch.isfinite(weight).all():
        raise ValueError("Nonfinite expert weight")
    return _closest_grid(weight.float())[0].reshape_as(weight).to(weight.dtype)


class CheckpointExperts:
    """Cache the current loader batch only. Warm tensorbins need no eigendecomposition."""

    def __init__(self, layer):
        self.source = layer["experts"]
        self.down = layer["routed_expert_down_proj.weight"]
        self.pairs = {}

    @cached_property
    def direction(self):
        return dominant_input(self.down)

    def weight(self, expert, projection):
        if projection not in ("w1", "w2") or not 0 <= expert < self.source.n:
            raise ValueError("Expected a valid routed expert and projection")
        pair = self.pairs.setdefault(expert, {})
        if projection not in pair:
            weight = self.source.weight(expert, projection)
            pair[projection] = project_bfp4(weight, self.direction) if projection == "w1" else round_projection(weight)
        return pair[projection]
