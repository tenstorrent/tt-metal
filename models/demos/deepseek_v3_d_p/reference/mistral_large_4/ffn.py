# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 feed-forward oracles: dense FFN, softmax top-k MoE, and the logit soft cap.

Semantic authority is HF transformers ``modeling_mistral_large4.py`` (``MistralLarge4TextMLP``,
``MistralLarge4TextTopkRouter``, ``MistralLarge4TextExperts``, ``MistralLarge4TextMoE`` and the end of
``MistralLarge4ForConditionalGeneration.forward``). Everything is computed in the dtype of the input
(float32 or float64). Projection weights are ``[out, in]``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from models.demos.deepseek_v3_d_p.reference.mistral_large_4.attention import rms_norm
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.config import ML4Dims


def ml4_dense_ffn(weights: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """``down(silu(gate(x)) * up(x))`` for ``weights`` with keys ``gate_proj``, ``up_proj``, ``down_proj``."""
    dtype = x.dtype
    hidden = F.silu(x @ weights["gate_proj"].to(dtype).T) * (x @ weights["up_proj"].to(dtype).T)
    return hidden @ weights["down_proj"].to(dtype).T


def ml4_route(dims: ML4Dims, gate_weight: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Router of a MoE layer for tokens ``x`` ``[tokens, hidden]``.

    Softmax over every expert's logit, the ``num_experts_per_tok`` largest, renormalized to sum to one
    and multiplied by ``routed_scaling_factor``. The router has no bias. Returns ``(weights, experts)``,
    both ``[tokens, num_experts_per_tok]``, in no particular order within a token.
    """
    scores = (x @ gate_weight.to(x.dtype).T).softmax(dim=-1)
    experts = scores.topk(dims.num_experts_per_tok, dim=-1, sorted=False).indices
    weights = scores.gather(1, experts)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * dims.routed_scaling_factor, experts


def ml4_moe(dims: ML4Dims, weights: dict, hidden_states: torch.Tensor) -> torch.Tensor:
    """MoE feed-forward: the routed experts' weighted outputs plus the shared expert.

    Args:
        weights: ``gate_weights`` (``{"weight"}``), ``routed_expert_weights`` (a sequence of dense-FFN
            weight dicts, indexed only for experts some token selects, so it may load lazily) and
            ``shared_expert_weights`` (a dense-FFN weight dict), as ``ML4Checkpoint.moe`` returns.
        hidden_states: ``[1, tokens, hidden_size]``, already normalized.
    """
    x = hidden_states[0]
    routed: Sequence[dict[str, torch.Tensor]] = weights["routed_expert_weights"]
    route_weights, experts = ml4_route(dims, weights["gate_weights"]["weight"], x)
    output = torch.zeros_like(x)
    # Ascending expert order fixes each token's summation order, as in HF.
    for expert in experts.unique().tolist():
        token, slot = (experts == expert).nonzero(as_tuple=True)
        contribution = ml4_dense_ffn(routed[expert], x[token]) * route_weights[token, slot, None]
        output.index_add_(0, token, contribution)
    return (output + ml4_dense_ffn(weights["shared_expert_weights"], x))[None]


def ml4_final_logits(
    dims: ML4Dims, hidden_states: torch.Tensor, norm_weight: torch.Tensor, lm_head_weight: torch.Tensor
) -> torch.Tensor:
    """Soft-capped logits of the last layer's output: ``cap * tanh(lm_head(norm(h)) / cap)``."""
    normalized = rms_norm(hidden_states, norm_weight, dims.rms_norm_eps)
    logits = normalized @ lm_head_weight.to(hidden_states.dtype).T
    cap = dims.final_logit_softcapping
    return torch.tanh(logits / cap) * cap
