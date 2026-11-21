# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision tower and projector in PyTorch.

A standalone copy of the Cosmos3-Edge vision path from HF transformers
(``models/cosmos3_edge/modeling_cosmos3_edge.py``, Apache-2.0): the packed
SigLIP2 encoder (``vlm.model.visual``) and the 2x2 patch merger
(``vlm.model.projector``), vendored so the reference does not depend on the
installed transformers version. Module and parameter names
match the checkpoint, so ``load_state_dict`` takes the HF keys with the
prefix stripped.

Inputs are packed: every frame's patches are concatenated along dim 0, in
the processor's block-major order (each 2x2 merge group is four consecutive
rows), and ``grid_thw`` holds one ``(t, h, w)`` patch grid per frame.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 16
    num_patches: int = 256
    spatial_merge_size: int = 2
    layer_norm_eps: float = 1e-6
    projector_hidden_size: int = 11520
    text_hidden_size: int = 2048

    @classmethod
    def from_hf_config(cls, config: dict, num_hidden_layers: int | None = None) -> "VisionConfig":
        vlm = config["vlm_config"]
        vision = vlm["vision_config"]
        assert vision["hidden_act"] == "gelu_pytorch_tanh", vision["hidden_act"]
        assert (
            num_hidden_layers is None or 1 <= num_hidden_layers <= vision["num_hidden_layers"]
        ), f"num_hidden_layers must be 1..{vision['num_hidden_layers']}, got {num_hidden_layers}"
        return cls(
            hidden_size=vision["hidden_size"],
            intermediate_size=vision["intermediate_size"],
            num_hidden_layers=vision["num_hidden_layers"] if num_hidden_layers is None else num_hidden_layers,
            num_attention_heads=vision["num_attention_heads"],
            num_channels=vision["num_channels"],
            patch_size=vision["patch_size"],
            num_patches=vision["num_patches"],
            spatial_merge_size=vision["spatial_merge_size"],
            layer_norm_eps=vision["layer_norm_eps"],
            projector_hidden_size=vlm["projector_hidden_size"],
            text_hidden_size=vlm["text_config"]["hidden_size"],
        )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size


def cu_seqlens_from_grid(grid_thw: torch.Tensor) -> torch.Tensor:
    """Frame boundaries in the packed sequence; every temporal slice is its own attention window."""
    lengths = (grid_thw[:, 1] * grid_thw[:, 2]).repeat_interleave(grid_thw[:, 0])
    return F.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)


def resize_position_embeddings(table: torch.Tensor, grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Resize the learned square position grid to every frame and pack it block-major.

    ``table`` is ``[side * side, hidden]``. Returns ``[sum(t * h * w), hidden]``.
    """
    side = int(table.shape[0] ** 0.5)
    source_dtype = table.dtype
    # antialias is not implemented for bf16 on CPU.
    grid = table.reshape(side, side, -1).permute(2, 0, 1).unsqueeze(0).float()
    m = spatial_merge_size
    chunks = []
    for t, h, w in grid_thw.tolist():
        resized = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        resized = resized.squeeze(0).permute(1, 2, 0).to(source_dtype)
        resized = resized.reshape(h // m, m, w // m, m, -1).transpose(1, 2).reshape(h * w, -1)
        chunks.append(resized.repeat(t, 1))
    return torch.cat(chunks, dim=0)


class VisionEmbeddings(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.patch_embedding = nn.Linear(config.patch_dim, config.hidden_size)
        self.position_embedding = nn.Embedding(config.num_patches, config.hidden_size)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        patch_embeds = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype))
        position_embeds = resize_position_embeddings(
            self.position_embedding.weight, grid_thw, self.config.spatial_merge_size
        )
        return patch_embeds + position_embeds


class VisionAttention(nn.Module):
    """Non-causal attention, block-diagonal over the frames of the packed sequence."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        dim = config.hidden_size
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.shape[0]

        def heads(x):
            return x.reshape(seq_len, self.num_heads, self.head_dim).transpose(0, 1)

        q = heads(self.q_proj(hidden_states))
        k = heads(self.k_proj(hidden_states))
        v = heads(self.v_proj(hidden_states))

        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        out = torch.cat(
            [
                F.scaled_dot_product_attention(qi, ki, vi, scale=self.scale)
                for qi, ki, vi in zip(q.split(lengths, dim=1), k.split(lengths, dim=1), v.split(lengths, dim=1))
            ],
            dim=1,
        )
        return self.out_proj(out.transpose(0, 1).reshape(seq_len, -1))


class VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class VisionEncoderLayer(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = VisionAttention(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = VisionMLP(config)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x), cu_seqlens)
        return x + self.mlp(self.layer_norm2(x))


class VisionEncoder(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.layers = nn.ModuleList([VisionEncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, cu_seqlens)
        return x


class VisionModel(nn.Module):
    """``vlm.model.visual``: embeddings, encoder, post-LayerNorm."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.embeddings = VisionEmbeddings(config)
        self.encoder = VisionEncoder(config)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(pixel_values, grid_thw)
        x = self.encoder(x, cu_seqlens_from_grid(grid_thw))
        return self.post_layernorm(x)


class PatchMerger(nn.Module):
    """``vlm.model.projector``: per-patch LayerNorm, 2x2 merge, MLP into the LLM width."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.input_hidden_size = config.hidden_size
        self.merged_hidden_size = config.hidden_size * config.spatial_merge_size**2
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.merged_hidden_size, config.projector_hidden_size)
        self.linear_fc2 = nn.Linear(config.projector_hidden_size, config.text_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block-major packing puts each 2x2 group in four consecutive rows.
        x = self.norm(x).reshape(-1, self.merged_hidden_size)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class VisionTower(nn.Module):
    """Vision model followed by the projector: packed patches in, LLM image tokens out."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.visual = VisionModel(config)
        self.projector = PatchMerger(config)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        return self.projector(self.visual(pixel_values, grid_thw))
