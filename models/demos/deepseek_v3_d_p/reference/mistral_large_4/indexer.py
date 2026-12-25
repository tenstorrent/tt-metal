# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4's hidden-state indexer, following HF MistralLarge4TextIndexer."""

import torch
from torch import nn

from models.demos.deepseek_v3.reference.modeling_deepseek import apply_rotary_pos_emb
from models.demos.deepseek_v3_d_p.reference.mla_reference import MLAReference, SoftmaxScaling


class ML4Indexer(nn.Module):
    """Rank causal keys from normalized hidden states. SSMax precedes RoPE here, unlike in attention."""

    def __init__(self, config):
        super().__init__()
        heads, width = config.index_n_heads, config.index_head_dim
        self.q_input_norm = nn.LayerNorm(config.hidden_size, eps=config.index_k_norm_eps)
        self.wq_b = nn.Linear(config.hidden_size, heads * width, bias=False)
        self.softmax_scaling = SoftmaxScaling(heads)
        self.wk = nn.Linear(config.hidden_size, width, bias=False)
        self.k_norm = nn.LayerNorm(width, eps=config.index_k_norm_eps)
        self.weights_proj = nn.Linear(config.hidden_size, heads, bias=False)
        self.topk = config.index_topk

    def forward(self, hidden: torch.Tensor, mla: MLAReference) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ranked positions (-1 for missing keys) and causal scores for one complete [tokens, hidden] prefill."""
        tokens = hidden.shape[0]
        positions = torch.arange(tokens)
        keys = self.k_norm(self.wk(hidden))
        width = keys.shape[-1]
        queries = self.wq_b(self.q_input_norm(hidden)).view(tokens, -1, width)
        heads = queries.shape[1]
        queries = self.softmax_scaling(queries.transpose(0, 1)[None], positions[None])
        if not mla.use_nope:
            # HF ranks keys in the half-split basis. Interleaving the same pairs for the
            # dot product changes FP32 reduction order and can reorder near ties.
            cos, sin = mla.lerope_cos_sin(positions, hidden.dtype, meta_style=False)
            rope = cos.shape[-1]
            q, k = apply_rotary_pos_emb(
                queries[..., :rope], keys[None, None, :, :rope], cos, sin, positions[None], meta_style=False
            )
            queries = torch.cat([q, queries[..., rope:]], dim=-1)
            keys = torch.cat([k[0, 0], keys[:, rope:]], dim=-1)
        queries = queries[0].transpose(0, 1)
        weights = self.weights_proj(hidden) * heads**-0.5

        # Bound the temporary [queries, heads, keys] tensor to 2**28 elements.
        block = max(1, 2**28 // (heads * tokens))
        scores = hidden.new_empty(tokens, tokens)
        for start in range(0, tokens, block):
            rows = slice(start, start + block)
            per_head = torch.relu((queries[rows] @ keys.T) * width**-0.5)
            scores[rows] = (weights[rows, None, :] @ per_head).squeeze(1)
        scores.masked_fill_(positions[None, :] > positions[:, None], -torch.inf)
        values, indices = scores.topk(min(self.topk, tokens), dim=-1)
        return indices.masked_fill(values == -torch.inf, -1), scores
