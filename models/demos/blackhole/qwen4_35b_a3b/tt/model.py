# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Lazy text-model integration oracle over any tensor source (real checkpoint or synthetic ``DictSource``).

CPU only. ``layers`` limits the chain to a prefix/subset of decoder layers (the full 40-layer model is ~110 GB and is
never run on CPU for real weights; use a short chain with one layer of each type).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import EMBEDDING_NAME, FINAL_MIXER_PREFIX, LM_HEAD_NAME
from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import rope_cos_sin
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual, GatedResidualWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.layer import DecoderLayer, LayerAux, LayerState
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import causal_mask


def text_rope(cfg: Qwen4Config, *, batch: int, length: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin ``[B,length,rope_dim]`` for text positions ``[0, length)`` (T = H = W)."""

    if not 0 < length <= cfg.max_position_embeddings:
        raise ValueError("text RoPE length is outside the configured context")
    positions = torch.arange(length).unsqueeze(0).expand(batch, -1)
    return rope_cos_sin(positions, cfg.qsa_rope_dim, cfg.rope_theta, mrope_section=cfg.mrope_section, dtype=dtype)


@dataclass(frozen=True)
class ModelState:
    position: int
    layers: dict[int, LayerState]


@dataclass(frozen=True)
class ModelOutput:
    residual: torch.Tensor  # 4H residual before the terminal mixer (also the MTP input)
    hidden_states: torch.Tensor  # after the mixer [B,S,H]
    logits: torch.Tensor | None
    state: ModelState
    aux: dict[int, LayerAux]


class TextModel:
    def __init__(self, source, cfg: Qwen4Config):
        self.source, self.cfg = source, cfg
        self.final_mixer = GatedResidual(GatedResidualWeights.load(source, cfg, FINAL_MIXER_PREFIX, inject=False), cfg)
        self._layers: dict[int, DecoderLayer] = {}

    def layer(self, index: int) -> DecoderLayer:
        if index not in self._layers:
            self._layers[index] = DecoderLayer.load(self.source, self.cfg, layer=index)
        return self._layers[index]

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input ids must be a torch.long [batch, sequence] tensor")
        if input_ids.numel() and not 0 <= int(input_ids.min()) <= int(input_ids.max()) < self.cfg.vocab_size:
            raise IndexError("input token is outside the vocabulary")
        return self.source.tensor_rows(EMBEDDING_NAME, input_ids)

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states, self.source.tensor(LM_HEAD_NAME))

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        state: ModelState | None = None,
        layers: Sequence[int] | None = None,
        return_logits: bool = True,
        layer_observer: Callable[[int, torch.Tensor, LayerState, LayerAux], None] | None = None,
    ) -> ModelOutput:
        cfg = self.cfg
        batch, sequence = input_ids.shape
        previous = 0 if state is None else state.position
        total = previous + sequence
        hidden = self.embed(input_ids).repeat(1, 1, cfg.residual_branches)
        positions = text_rope(cfg, batch=batch, length=total, dtype=hidden.dtype)
        mask = causal_mask(batch, sequence, previous)
        next_layers, aux = {}, {}
        for index in range(cfg.num_hidden_layers) if layers is None else layers:
            hidden, next_layers[index], aux[index] = self.layer(index).forward(
                hidden,
                input_ids=input_ids,
                position_embeddings=positions,
                attention_mask=mask,
                state=None if state is None else state.layers.get(index),
            )
            if layer_observer is not None:
                layer_observer(index, hidden, next_layers[index], aux[index])
        mixed = self.final_mixer.mix(hidden)
        logits = self.logits(mixed) if return_logits else None
        return ModelOutput(hidden, mixed, logits, ModelState(total, next_layers), aux)
