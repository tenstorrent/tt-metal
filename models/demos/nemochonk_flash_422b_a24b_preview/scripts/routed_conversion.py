# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-only conversion before the ordinary transposed BFP4_B pack."""

import hashlib

import numpy as np
import torch
from numba import njit, prange

from .routed_layout import PAIR_BLOCKS
from .routed_rounding import RoundedExperts, _closest_grid, round_projection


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


class CheckpointExperts(RoundedExperts):
    """Materialize each matrix once for packing, CPU comparisons and its content digest."""

    def __init__(self, layer):
        super().__init__(layer)
        self.pairs = {}

    def weight(self, expert, projection):
        if projection not in ("w1", "w2") or not 0 <= expert < self.source.n:
            raise ValueError("Expected a valid routed expert and projection")
        pair = self.pairs.setdefault(expert, {})
        if projection not in pair:
            w = self.source.weight(expert, projection)
            pair[projection] = self._up_weight(expert, w) if projection == "w1" else round_projection(w)
        return pair[projection]

    def _up_weight(self, expert, weight):
        return project_bfp4(weight, self.direction)


class HalfInputExperts(CheckpointExperts):
    """Uniform two-term BFP4_B on the first half of W1. Store the correction compactly."""

    def __init__(self, layer):
        super().__init__(layer)
        if not self.direction.numel() or self.direction.numel() % 64:
            raise ValueError("Both halves of the W1 input axis must contain whole 32-column tiles")
        self.delta = {}

    def _up_weight(self, expert, weight):
        if weight.shape[1] != self.direction.numel():
            raise ValueError("W1 input width must match the latent projection")
        # The first half has a second term. Use the remaining ties to reduce
        # directional error in the single-term half, independently of the first.
        split = self.direction.numel() // 2
        first = round_projection(weight[:, :split].contiguous())
        last = project_bfp4(weight[:, split:].contiguous(), self.direction[split:])
        self.delta[expert] = round_projection(weight[:, :split].float() - first.float()).to(weight.dtype)
        return torch.cat((first, last), dim=1)

    @torch.inference_mode()
    def effective_weight(self, expert, projection):
        """CPU reference for a single activation after the two products accumulate."""
        primary = self.weight(expert, projection)
        if projection == "w2":
            return primary
        delta = self.delta[expert]
        effective = primary.to(dtype=torch.float32, copy=True)
        effective[:, : delta.shape[1]].add_(delta)
        return effective

    def verify_deltas(self):
        from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip

        if set(self.delta) != set(range(self.source.n)):
            raise ValueError("Expected one W1 correction for every routed expert")
        for expert, delta in self.delta.items():
            primary = self.pairs[expert]["w1"]
            if (
                delta.shape != (primary.shape[0], primary.shape[1] // 2)
                or delta.dtype != torch.bfloat16
                or not torch.equal(delta, _bfp4_round_trip(delta))
            ):
                raise ValueError(f"Invalid BFP4_B W1 correction for expert {expert}")


class HalfInputCorrection:
    """Present compact W1 matrices to the shared split-down loader and its CPU replay."""

    def __init__(self, weights, per_chip):
        if not isinstance(weights, HalfInputExperts) or per_chip < 1 or weights.source.n % per_chip:
            raise ValueError("Expected half-input W1 weights and equal expert counts on each chip")
        self.fitted = weights
        self.delta = weights.delta
        self.per_chip = per_chip
        self.k_blocks, remainder = divmod(weights.direction.numel() // 2, 256)
        if remainder or self.k_blocks == 0:
            raise ValueError("Each correction must span complete 256-input blocks")

    def prepare(self, owners):
        # The correction applies to every expert. Keep both the router order
        # and the previously chosen physical slots, including any balancing.
        n = self.fitted.source.n
        if owners.shape != (n // self.per_chip, self.per_chip) or not torch.equal(
            owners.flatten().sort().values, torch.arange(n)
        ):
            raise ValueError("Expected every expert exactly once on its original owner")
        self.fitted.verify_deltas()
        return owners

    def weight(self, expert, projection):
        return self.fitted.effective_weight(expert, projection)


def _prefix(x, groups, width):
    return x.view(x.shape[0], groups, -1)[:, :, :width]


def _terms(weight, groups, width, direction=None):
    if weight.ndim != 2 or weight.shape[1] % groups or not 0 < width <= weight.shape[1] // groups:
        raise ValueError("Invalid correction slice")
    # A single-term suffix can use ties to reduce error along the common latent direction.
    if direction is not None and width < weight.shape[1]:
        first = round_projection(weight[:, :width].contiguous())
        tail = project_bfp4(weight[:, width:].contiguous(), direction[width:])
        primary = torch.cat((first, tail), dim=1)
    else:
        primary = round_projection(weight)
    err = _prefix(weight, groups, width).float() - _prefix(primary, groups, width).float()
    delta = round_projection(err.reshape(weight.shape[0], -1)).to(dtype=weight.dtype)
    return primary, delta


class PairedExperts(CheckpointExperts):
    """Materialize all four terms once per expert, in original checkpoint order."""

    def __init__(self, layer, conversion):
        super().__init__(layer)
        self.up, self.down = PAIR_BLOCKS[conversion]
        self.up_delta = {}
        self.down_delta = {}

    def _up_weight(self, expert, weight):
        primary, self.up_delta[expert] = _terms(weight, 1, self.up * 256, self.direction)
        return primary

    def weight(self, expert, projection):
        if projection == "w2" and 0 <= expert < self.source.n and expert not in self.down_delta:
            weight = self.source.weight(expert, projection)
            main, self.down_delta[expert] = _terms(weight, 8, self.down * 64)
            self.pairs.setdefault(expert, {})[projection] = main
        return super().weight(expert, projection)


class PairedCorrection:
    """Same owner order for packing and the CPU sum of both terms before the activation or reduction."""

    def __init__(self, experts, per_chip=32):
        self.fitted = experts
        self.k_blocks, self.down_k_blocks = experts.up, experts.down
        self.per_chip = per_chip
        self.delta, self.down_delta = experts.up_delta, experts.down_delta

    def prepare(self, owners):
        from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip

        n = self.fitted.source.n
        if owners.shape != (n // self.per_chip, self.per_chip) or not torch.equal(
            owners.flatten().sort().values, torch.arange(n)
        ):
            raise ValueError("Expected every expert once on its original owner")
        for name, deltas, cols in (
            ("w1", self.delta, self.k_blocks * 256),
            ("w2", self.down_delta, self.down_k_blocks * 8 * 64),
        ):
            if set(deltas) != set(range(n)):
                raise ValueError(f"Incomplete {name} corrections")
            for e, d in deltas.items():
                if (
                    d.shape != (self.fitted.pairs[e][name].shape[0], cols)
                    or d.dtype != torch.bfloat16
                    or not torch.equal(d, _bfp4_round_trip(d))
                ):
                    raise ValueError(f"Invalid {name} correction for expert {e}")
        return owners

    def weight(self, expert, projection):
        out = self.fitted.weight(expert, projection).to(dtype=torch.float32, copy=True)
        pieces, width, deltas = (
            (1, self.k_blocks * 256, self.delta)
            if projection == "w1"
            else (8, self.down_k_blocks * 64, self.down_delta)
        )
        target = _prefix(out, pieces, width)
        target.add_(deltas[expert].view_as(target))
        return out

    def bind_down(self, primary_digest):
        digest = hashlib.sha256(bytes.fromhex(primary_digest))
        for i in range(self.fitted.source.n):
            w = self.down_delta[i]
            digest.update(f"{i}/down_residual/{tuple(w.shape)}".encode())
            digest.update(w.contiguous().view(torch.int16).numpy())
        return digest.hexdigest()

    def check_traffic(self, layout):
        """Validate the actual down stream including its second term."""
        assert layout["nongated"] and layout["down_ksplit"] == 8 and layout["down_k_tiles"] == 28
        assert layout["down_weights_per_load"] and layout["down_weight_ring_experts"] == 2
        assert layout["gate_up_weight_ring_blocks"] == 2 * layout["gate_up_k_blocks"]
        assert layout["dram_banks"] == layout["gate_up_weight_slots"] == 8
        assert layout["down_residual_k_blocks"] == self.down_k_blocks
        assert layout["down_columns_per_core"] == [8] * 48
        assert layout["gate_up_k_blocks"] == 6 and layout["up_residual_k_blocks"] == self.k_blocks
        blocks = 14 + self.down_k_blocks
        for e in range(self.per_chip):
            reads = [0] * 8
            for pattern in layout["down_bank_patterns"]:
                for b in range(e * blocks, (e + 1) * blocks):
                    reads[pattern[b % 8]] += 1
            assert reads == [6 * blocks] * 8, (e, reads)
        up_tiles = 7 * 4 * 8 * (6 + self.k_blocks)
        return 8 * self.per_chip * (up_tiles + 6 * blocks * 16) * 576


def checkpoint_experts(layer, conversion):
    """Use one conversion across the 16 owners, independent of the prompt and expert placement."""
    if conversion == "projected":
        return CheckpointExperts(layer), None
    if conversion == "half-w1":
        experts = HalfInputExperts(layer)
        if experts.source.n != 512:
            raise ValueError("Flash half W1 expects 512 experts on the 4x4 stage")
        return experts, HalfInputCorrection(experts, 32)
    if conversion in PAIR_BLOCKS:
        experts = PairedExperts(layer, conversion)
        if experts.source.n != 512:
            raise ValueError("Flash paired corrections expect 512 experts on the 4x4 stage")
        return experts, PairedCorrection(experts)
    raise ValueError(f"Unknown checkpoint conversion {conversion!r}")
