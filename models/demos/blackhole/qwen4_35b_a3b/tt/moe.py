# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MoE oracle: softmax router (top-k, renormalized), routed experts, shared expert with a sigmoid scalar gate.

``gate_up_proj[e]`` is ``[2I, H]``: rows ``[0, I)`` = gate, ``[I, 2I)`` = up (so an intermediate-dim split must take
gate rows ``[a,b)`` AND up rows ``[I+a, I+b)``, never a contiguous slice of the fused rows). ``partitioned_forward``
returns the per-chip PARTIAL outputs of a ``MoeLayout`` (EP over expert groups x TP inside an expert) with the
shared expert split over all chips and folded into every chip's partial; their sum is the full output
(the single all-reduce of the block).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b.config import MoeLayout, Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import router_topk


@dataclass(frozen=True)
class MoeRouting:
    logits: torch.Tensor
    scores: torch.Tensor  # [T, top_k], model dtype
    indices: torch.Tensor  # [T, top_k]


class MoeWeights:
    """Lazy MoE weights; experts are read one at a time from the source."""

    def __init__(self, source, cfg: Qwen4Config, prefix: str):
        """``prefix`` is ``model.language_model.layers.N.mlp`` or ``mtp.layers.J.mlp``."""

        self.source, self.cfg, self.prefix = source, cfg, prefix
        self._experts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _t(self, name: str) -> torch.Tensor:
        return self.source.tensor(f"{self.prefix}.{name}")

    @cached_property
    def router(self) -> torch.Tensor:
        return self._t("gate.weight")

    @cached_property
    def shared(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(gate_proj, up_proj, down_proj, scalar gate [1,H])."""

        return (
            self._t("shared_expert.gate_proj.weight"),
            self._t("shared_expert.up_proj.weight"),
            self._t("shared_expert.down_proj.weight"),
            self._t("shared_expert_gate.weight"),
        )

    def expert(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(gate_up ``[2I, H]``, down ``[H, I]``) of one routed expert."""

        if not 0 <= index < self.cfg.num_experts:
            raise IndexError(f"expert {index} is outside [0, {self.cfg.num_experts})")
        if index not in self._experts:
            pick = (slice(index, index + 1), slice(None), slice(None))
            self._experts[index] = tuple(
                self.source.tensor_slice(f"{self.prefix}.experts.{n}", pick).squeeze(0)
                for n in ("gate_up_proj", "down_proj")
            )
        return self._experts[index]


class Moe:
    def __init__(self, weights: MoeWeights):
        self.weights, self.cfg = weights, weights.cfg

    def route(self, hidden_states: torch.Tensor) -> MoeRouting:
        logits = F.linear(hidden_states.reshape(-1, self.cfg.hidden_size), self.weights.router)
        scores, indices = router_topk(logits, self.cfg.top_k, self.cfg.norm_topk_prob)
        return MoeRouting(logits, scores, indices)

    def _routed(self, flat: torch.Tensor, routing: MoeRouting, experts=None, inter=None) -> torch.Tensor:
        """Routed output restricted to ``experts`` (range) and the intermediate slice ``inter`` (range) if given."""

        big_i = self.cfg.expert_intermediate_size
        a, b = inter if inter is not None else (0, big_i)
        output = torch.zeros_like(flat)
        for expert in torch.unique(routing.indices).tolist():
            if experts is not None and not experts[0] <= expert < experts[1]:
                continue
            token, slot = torch.where(routing.indices == expert)
            gate_up, down = self.weights.expert(expert)
            current = flat[token]
            hidden = F.silu(F.linear(current, gate_up[a:b])) * F.linear(current, gate_up[big_i + a : big_i + b])
            current = F.linear(hidden, down[:, a:b]) * routing.scores[token, slot, None]
            output.index_add_(0, token, current.to(output.dtype))
        return output

    def _shared(self, flat: torch.Tensor, inter=None) -> torch.Tensor:
        gate, up, down, _ = self.weights.shared
        a, b = inter if inter is not None else (0, gate.shape[0])
        return F.linear(F.silu(F.linear(flat, gate[a:b])) * F.linear(flat, up[a:b]), down[:, a:b])

    def __call__(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, MoeRouting]:
        flat = hidden_states.reshape(-1, self.cfg.hidden_size)
        routing = self.route(flat)
        scalar = torch.sigmoid(F.linear(flat, self.weights.shared[3]))
        return (self._routed(flat, routing) + scalar * self._shared(flat)).reshape(hidden_states.shape), routing

    def partitioned_forward(self, hidden_states: torch.Tensor, layout: MoeLayout) -> tuple[torch.Tensor, ...]:
        """Per-chip partial outputs (each ``[..., H]``); ``sum(partials)`` equals ``__call__``'s output."""

        shared_width = self.cfg.shared_expert_intermediate_size
        if shared_width % layout.chips:
            raise ValueError(f"shared expert {shared_width} does not split over {layout.chips} chips")
        flat = hidden_states.reshape(-1, self.cfg.hidden_size)
        routing = self.route(flat)
        scalar = torch.sigmoid(F.linear(flat, self.weights.shared[3]))  # replicated input: every chip computes it
        share = shared_width // layout.chips
        partials = []
        for chip in range(layout.chips):
            experts, inter = layout.chip_slice(chip)
            routed = self._routed(flat, routing, experts=experts, inter=inter)
            shared = self._shared(flat, inter=(chip * share, (chip + 1) * share))
            partials.append((routed + scalar * shared).reshape(hidden_states.shape))
        return tuple(partials)
