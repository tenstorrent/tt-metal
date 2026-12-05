# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Decoder layer composition of the component oracles (backbone layer or MTP layer).

``[PLE] -> HC read -> GDN | QSA -> HC write -> HC read -> MoE -> HC write`` on the 4-stream residual ``[B,S,4H]``.
An integration oracle, not a device layer: the QSA value path is dense over the selected-token mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR, Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.tt.gdn import Gdn, GdnState, GdnWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual, GatedResidualWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.moe import Moe, MoeRouting, MoeWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.ple import HostPLEEmbedding, Ple, PleState, PleWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import Qsa, QsaState, QsaWeights


@dataclass(frozen=True)
class LayerState:
    attention: GdnState | QsaState | None
    ple: PleState | None


@dataclass(frozen=True)
class LayerAux:
    routing: MoeRouting
    selected_tokens: torch.Tensor | None


class DecoderLayer:
    def __init__(self, cfg: Qwen4Config, kind: str, attention, attention_gr, mlp, mlp_gr, ple: Ple | None = None):
        self.cfg, self.kind, self.attention, self.mlp, self.ple = cfg, kind, attention, mlp, ple
        self.attention_gr, self.mlp_gr = attention_gr, mlp_gr

    @classmethod
    def load(cls, source, cfg: Qwen4Config, *, layer: int | None = None, mtp: int | None = None) -> "DecoderLayer":
        """Exactly one of ``layer`` (backbone index) or ``mtp`` (MTP layer index)."""

        if (layer is None) == (mtp is None):
            raise ValueError("select exactly one backbone layer or MTP layer")
        if layer is not None:
            if not 0 <= layer < cfg.num_hidden_layers:
                raise ValueError(f"layer {layer} is outside [0, {cfg.num_hidden_layers})")
            prefix, kind = f"model.language_model.layers.{layer}", cfg.layer_types[layer]
        else:
            if not 0 <= mtp < cfg.mtp_layers:
                raise ValueError(f"MTP layer {mtp} is outside [0, {cfg.mtp_layers})")
            prefix, kind = f"mtp.layers.{mtp}", cfg.mtp_layer_types[mtp]
        attention = (
            Gdn(GdnWeights.load(source, cfg, prefix)) if kind == LINEAR else Qsa(QsaWeights.load(source, cfg, prefix))
        )
        ple = None
        if layer in cfg.ple_layers:
            ple = Ple(HostPLEEmbedding(source, cfg, layer), PleWeights.load(source, cfg, layer))
        gr = lambda block: GatedResidual(  # noqa: E731
            GatedResidualWeights.load(source, cfg, f"{prefix}.{block}_hyper_connection"), cfg
        )
        return cls(cfg, kind, attention, gr("attn"), Moe(MoeWeights(source, cfg, f"{prefix}.mlp")), gr("mlp"), ple)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        state: LayerState | None = None,
    ) -> tuple[torch.Tensor, LayerState, LayerAux]:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.cfg.residual_width:
            raise ValueError(f"decoder residual must be [batch, sequence, {self.cfg.residual_width}]")
        attention_state = None if state is None else state.attention
        ple_state = None if state is None else state.ple
        if self.ple is not None:
            if input_ids is None:
                raise ValueError("a PLE layer needs the raw token ids")
            ple_output, ple_state = self.ple.forward(hidden_states, input_ids, ple_state)
            hidden_states = hidden_states + ple_output
        elif ple_state is not None:
            raise ValueError("non-PLE layer received PLE state")

        block_input, gr_state = self.attention_gr.read(hidden_states)
        selected = None
        if self.kind == LINEAR:
            attention_output, attention_state = self.attention.forward(block_input, attention_state)
        else:
            if position_embeddings is None or attention_mask is None:
                raise ValueError("a QSA layer needs position embeddings and a causal mask")
            attention_output, attention_state, selected = self.attention.forward(
                block_input, position_embeddings, attention_mask, state=attention_state
            )
        hidden_states = self.attention_gr.write(attention_output, gr_state)

        block_input, gr_state = self.mlp_gr.read(hidden_states)
        mlp_output, routing = self.mlp(block_input)
        hidden_states = self.mlp_gr.write(mlp_output, gr_state)
        return hidden_states, LayerState(attention_state, ple_state), LayerAux(routing, selected)
