# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge language model in PyTorch.

A standalone copy of the Cosmos3-Edge text path from HF transformers
(``models/cosmos3_edge/modeling_cosmos3_edge.py``, Apache-2.0): the decoder
(``vlm.model.language_model``) and ``vlm.lm_head``, vendored so the reference
does not depend on the installed transformers version. Module and parameter names
match the checkpoint, so ``load_state_dict`` takes the HF keys with the prefix
stripped.

The model runs one sequence (batch 1) on input embeddings, so the caller merges
the image tokens into the text embeddings first. Positions are M-RoPE: every token
has a temporal, height and width position (``[3, seq_len]``); text tokens carry the
same value in all three.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.experimental.alpamayo2_edge.config import TextConfig
from models.experimental.alpamayo2_edge.host.mrope import mrope_cos_sin
from models.experimental.alpamayo2_edge.weights import text_state_dicts


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class KVCache:
    """Keys and values ``[kv_heads, cached_len, head_dim]`` of every layer, appended in token order.
    Its owner passes it to the model on every call; the TTNN model instead preallocates one
    ``TtLayerKVCache`` per layer and keeps them."""

    def __init__(self, num_layers: int):
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers

    def length(self, layer: int = 0) -> int:
        return 0 if self.keys[layer] is None else self.keys[layer].shape[1]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.keys[layer] is not None:
            k = torch.cat([self.keys[layer], k], dim=1)
            v = torch.cat([self.values[layer], v], dim=1)
        self.keys[layer], self.values[layer] = k, v
        return k, v


class TextRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x


class TextAttention(nn.Module):
    """Causal GQA attention; new tokens attend to every cached token and to themselves."""

    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        hidden = config.hidden_size
        self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        seq_len = x.shape[0]

        def heads(t, n):
            return t.reshape(seq_len, n, self.head_dim).transpose(0, 1)

        q = apply_rotary(heads(self.q_proj(x), self.num_heads), cos, sin)
        k = apply_rotary(heads(self.k_proj(x), self.num_kv_heads), cos, sin)
        v = heads(self.v_proj(x), self.num_kv_heads)
        past = 0
        if cache is not None:
            past = cache.length(self.layer_idx)
            k, v = cache.update(self.layer_idx, k, v)
        groups = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(groups, dim=0)
        v = v.repeat_interleave(groups, dim=0)
        # Query i sits at cache index past + i and sees keys up to that index.
        mask = torch.arange(k.shape[1])[None, :] <= torch.arange(past, past + seq_len)[:, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(0, 1).reshape(seq_len, -1))


class TextMLP(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)).square())


class TextDecoderLayer(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = TextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = TextAttention(config, layer_idx)
        self.post_attention_layernorm = TextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = TextMLP(config)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextModel(nn.Module):
    """``vlm.model.language_model``: token embedding, decoder layers, final RMSNorm."""

    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TextDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = TextRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self, inputs_embeds: torch.Tensor, position_ids: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        """``inputs_embeds`` ``[seq_len, hidden]`` at positions ``[3, seq_len]`` -> ``[seq_len, hidden]``."""
        cos, sin = mrope_cos_sin(self.config, position_ids)
        x = inputs_embeds
        for layer in self.layers:
            x = layer(x, cos, sin, cache)
        return self.norm(x)


class LanguageModel(nn.Module):
    """Decoder followed by ``vlm.lm_head``: embeddings in, next-token logits out."""

    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.model = TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @classmethod
    def from_checkpoint(cls, config: TextConfig) -> "LanguageModel":
        """The model in float32 on the checkpoint's weights, down to ``config``'s decoder layers."""
        model = cls(config)
        text, lm_head = text_state_dicts(config)
        model.model.load_state_dict(text)
        model.lm_head.load_state_dict(lm_head)
        return model.float().eval()

    def forward(
        self, inputs_embeds: torch.Tensor, position_ids: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        return self.lm_head(self.model(inputs_embeds, position_ids, cache))
