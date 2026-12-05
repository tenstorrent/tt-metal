# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MTP oracle: input fusion of (next-token embedding, 4-stream hidden) + the MTP decoder layer + terminal mixer.

Checkpoint names: ``mtp.pre_fc_norm_embedding`` / ``mtp.pre_fc_norm_hidden`` (HF ``enorm`` / ``hnorm``),
``mtp.fc_embedding`` / ``mtp.fc_hidden`` (HF ``e_proj`` / ``h_proj``), ``mtp.hyper_connection_mixer`` and
``mtp.layers.J`` (a normal decoder layer, no PLE). The hidden input is the backbone's 4H residual BEFORE its terminal
mixer; the 4H result of the MTP layer (before the MTP mixer) is what the next draft step chains on.

``MTP_HIDDEN_NORM`` is the granularity of ``pre_fc_norm_hidden``: OPEN question (HF per stream vs SGLang global), see
``reference.mtp_input_fusion`` and RESULT.md; callers may override per call.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import mtp_input_fusion
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidual, GatedResidualWeights

MTP_HIDDEN_NORM = "stream"  # HF modeling_layers.MtpLayerHC (primary reference); SGLang/qwen38 oracle use "global"


@dataclass(frozen=True)
class MtpInputWeights:
    embedding_norm: torch.Tensor
    hidden_norm: torch.Tensor
    fc_embedding: torch.Tensor
    fc_hidden: torch.Tensor

    @classmethod
    def load(cls, source, cfg: Qwen4Config) -> "MtpInputWeights":
        h = cfg.hidden_size
        weights = cls(
            embedding_norm=source.tensor("mtp.pre_fc_norm_embedding.weight"),
            hidden_norm=source.tensor("mtp.pre_fc_norm_hidden.weight"),
            fc_embedding=source.tensor("mtp.fc_embedding.weight"),
            fc_hidden=source.tensor("mtp.fc_hidden.weight"),
        )
        expected = {
            "embedding_norm": (h,),
            "hidden_norm": (cfg.residual_width,),
            "fc_embedding": (h, h),
            "fc_hidden": (h, h),
        }
        for name, shape in expected.items():
            if tuple(getattr(weights, name).shape) != shape:
                raise ValueError(f"MTP {name} must be {shape}, got {tuple(getattr(weights, name).shape)}")
        return weights


class Mtp:
    """``layers``: the MTP decoder layers (``tt.layer.DecoderLayer``, optional for input-fusion-only use)."""

    def __init__(self, cfg: Qwen4Config, inputs: MtpInputWeights, mixer: GatedResidualWeights, layers=()):
        self.cfg, self.inputs, self.mixer, self.layers = cfg, inputs, GatedResidual(mixer, cfg), tuple(layers)

    @classmethod
    def load(cls, source, cfg: Qwen4Config, layers=()) -> "Mtp":
        mixer = GatedResidualWeights.load(source, cfg, "mtp.hyper_connection_mixer", inject=False)
        return cls(cfg, MtpInputWeights.load(source, cfg), mixer, layers)

    def fuse(self, input_embedding: torch.Tensor, hidden_state: torch.Tensor, *, hidden_norm: str = MTP_HIDDEN_NORM):
        w, c = self.inputs, self.cfg
        return mtp_input_fusion(
            input_embedding,
            hidden_state,
            w.embedding_norm,
            w.hidden_norm,
            w.fc_embedding,
            w.fc_hidden,
            c.residual_branches,
            c.hidden_size,
            c.rms_norm_eps,
            hidden_norm=hidden_norm,
        )

    def forward(
        self, input_embedding, hidden_state, *, hidden_norm: str = MTP_HIDDEN_NORM, states=None, **layer_kwargs
    ):
        """One draft step: ``(chained 4H hidden, hidden after the MTP mixer ``[B,S,H]`` for the LM head, layer states)``."""

        x = self.fuse(input_embedding, hidden_state, hidden_norm=hidden_norm)
        states = list(states) if states is not None else [None] * len(self.layers)
        for j, layer in enumerate(self.layers):
            x, states[j], _ = layer.forward(x, state=states[j], **layer_kwargs)
        return x, self.mixer.mix(x), tuple(states)
