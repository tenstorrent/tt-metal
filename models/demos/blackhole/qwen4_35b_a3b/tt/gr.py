# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Hyper-connection ("gated residual") read/write oracle, plus the terminal mixer (read without injection).

The agreed design keeps the 4-stream residual and these weights replicated per chip, so there is no TP helper here:
a device implementation computes exactly this on every chip.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import (
    gated_residual_injection,
    gated_residual_read,
    gated_residual_write,
)


@dataclass(frozen=True)
class GatedResidualWeights:
    norm: torch.Tensor  # hc_norm.weight [S*H]
    down: torch.Tensor  # input_mix_weight_down [R, S*H]
    up: torch.Tensor  # input_mix_weight_up [S*H, R]
    inject: torch.Tensor | None  # block_inject_weight [S, S*H]; None for the terminal mixers

    @classmethod
    def load(cls, source, cfg: Qwen4Config, prefix: str, *, inject: bool = True) -> "GatedResidualWeights":
        """``prefix`` is e.g. ``model.language_model.layers.3.attn_hyper_connection`` or ``mtp.hyper_connection_mixer``."""

        width = cfg.residual_width
        weights = cls(
            norm=source.tensor(f"{prefix}.hc_norm.weight"),
            down=source.tensor(f"{prefix}.input_mix_weight_down.weight"),
            up=source.tensor(f"{prefix}.input_mix_weight_up.weight"),
            inject=source.tensor(f"{prefix}.block_inject_weight.weight") if inject else None,
        )
        expected = {"norm": (width,), "down": (cfg.residual_rank, width), "up": (width, cfg.residual_rank)}
        if inject:
            expected["inject"] = (cfg.residual_branches, width)
        for name, shape in expected.items():
            if tuple(getattr(weights, name).shape) != shape:
                raise ValueError(f"{prefix}: {name} must be {shape}, got {tuple(getattr(weights, name).shape)}")
        return weights


@dataclass(frozen=True)
class GatedResidualState:
    residual: torch.Tensor  # the un-normalized residual that the write adds to
    injection: torch.Tensor  # [..., S]


class GatedResidual:
    def __init__(self, weights: GatedResidualWeights, cfg: Qwen4Config):
        self.weights, self.cfg = weights, cfg

    def read(self, residual: torch.Tensor) -> tuple[torch.Tensor, GatedResidualState]:
        """Block input ``[..., H]`` (mean over streams of gate * normalized stream) and the state for the write."""

        if self.weights.inject is None:
            raise ValueError("a mixer has no injection; call mix()")
        cfg, w = self.cfg, self.weights
        x, normalized = gated_residual_read(
            residual, w.norm, w.down, w.up, cfg.residual_branches, cfg.hidden_size, cfg.rms_norm_eps
        )
        return x, GatedResidualState(residual, gated_residual_injection(normalized, w.inject, cfg.residual_branches))

    def write(self, block_output: torch.Tensor, state: GatedResidualState) -> torch.Tensor:
        return gated_residual_write(
            block_output, state.residual, state.injection, self.cfg.residual_branches, self.cfg.hidden_size
        )

    def mix(self, residual: torch.Tensor) -> torch.Tensor:
        """Terminal mixer (backbone end / MTP end): ``read`` without injection. There is no final RMSNorm."""

        cfg, w = self.cfg, self.weights
        return gated_residual_read(
            residual, w.norm, w.down, w.up, cfg.residual_branches, cfg.hidden_size, cfg.rms_norm_eps
        )[0]
