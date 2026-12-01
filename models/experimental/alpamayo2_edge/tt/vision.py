# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""SigLIP2 vision tower and patch-merger projector on device, composed from tt_dit vision modules.

The blocks are tt_dit `Qwen3VlVisionBlock`s. SigLIP2 has no rotary embedding, so they run with an identity RoPE
(cos=1, sin=0): the rotation becomes a no-op, and the q/k channel permutation the block applies at load
(`rope_permute_qk`) is the same on q and k, so q.k is unchanged.
"""

from __future__ import annotations

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import Alpamayo2EdgeConfig, ProjectorConfig, VisionConfig
from models.experimental.alpamayo2_edge.common.vision import vision_cu_seqlens, vision_position_embeddings
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tt.utils import round_up
from models.experimental.alpamayo2_edge.tt.model_config import PROJECTOR_WEIGHT_DTYPE
from models.tt_dit.encoders.qwen3vl.vision_qwen3vl import Qwen3VlVisionBlock, Qwen3VlVisionPatchMerger
from models.tt_dit.encoders.vision import VisionPatchEmbed
from models.tt_dit.layers.linear import Linear
from models.tt_dit.layers.module import Module, ModuleList
from models.tt_dit.layers.normalization import LayerNorm
from models.tt_dit.utils.tensor import bf16_tensor

# Checkpoint key of the learned position grid, which `PosEmbedCache` resizes on the host.
POS_EMBED_KEY = "embeddings.position_embedding.weight"


def identity_rope(n: int, *, device: ttnn.Device, head_dim: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """`(cos, sin)` = (ones, zeros), shaped like `vision_rope_tensors` for `n` rows: `(n, padded_head_dim)`."""
    padded_head_dim = round_up(head_dim, ttnn.TILE_SIZE)
    cos = bf16_tensor(torch.ones(n, padded_head_dim), device=device)
    sin = bf16_tensor(torch.zeros(n, padded_head_dim), device=device)
    return cos, sin


class PosEmbedCache:
    """Device position embeddings per image-grid layout.

    The camera resolutions are fixed, so each layout is interpolated on the host and uploaded once.
    """

    def __init__(self, pos_weight: torch.Tensor, *, merge: int, device: ttnn.Device) -> None:
        self._pos_weight = pos_weight
        self._merge = merge
        self._device = device
        self._cache: dict[tuple, ttnn.Tensor] = {}

    def get(self, grid_thw: torch.Tensor) -> ttnn.Tensor:
        key = tuple(map(tuple, grid_thw.tolist()))
        if key not in self._cache:
            pos = vision_position_embeddings(self._pos_weight, grid_thw, self._merge)
            self._cache[key] = bf16_tensor(pos, device=self._device)
        return self._cache[key]


class TtProjector(Qwen3VlVisionPatchMerger):
    """tt_dit's pre-shuffle patch merger with the checkpoint's widths.

    Each `merge**2` consecutive rows become one token through LayerNorm, fc1, exact GELU and fc2. Unlike Qwen3-VL's
    merger, fc1 widens the merged row to `pcfg.hidden` instead of keeping its width.
    """

    def __init__(self, vcfg: VisionConfig, pcfg: ProjectorConfig, *, device: ttnn.Device) -> None:
        super().__init__(
            hidden_size=vcfg.hidden,
            out_hidden_size=pcfg.out,
            spatial_merge_size=vcfg.merge,
            norm_eps=pcfg.norm_eps,
            use_postshuffle_norm=False,
            mesh_device=device,
        )
        # Parameters are allocated when loaded, so the replaced linears cost nothing.
        self.linear_fc1 = Linear(
            self.merged_size, pcfg.hidden, bias=True, dtype=PROJECTOR_WEIGHT_DTYPE, mesh_device=device
        )
        self.linear_fc2 = Linear(pcfg.hidden, pcfg.out, bias=True, dtype=PROJECTOR_WEIGHT_DTYPE, mesh_device=device)


class TtVisionTower(Module):
    """Patch embedding + position embedding, `vcfg.layers` SigLIP2 blocks, `post_layernorm` and the projector.

    The position table `[side**2, hidden]` stays on the host (`pos_embeds`), resized to each image grid.
    """

    def __init__(
        self, vcfg: VisionConfig, pcfg: ProjectorConfig, *, pos_table: torch.Tensor, device: ttnn.Device
    ) -> None:
        super().__init__()
        self.device = device
        self.pos_embeds = PosEmbedCache(pos_table, merge=vcfg.merge, device=device)
        self.head_dim = vcfg.hidden // vcfg.heads
        self.patch_embed = VisionPatchEmbed(
            in_channels=3,
            hidden_size=vcfg.hidden,
            patch_size=vcfg.patch,
            temporal_patch_size=1,
            bias=True,
            mesh_device=device,
        )
        self.blocks = ModuleList(
            Qwen3VlVisionBlock(
                hidden_size=vcfg.hidden,
                num_heads=vcfg.heads,
                intermediate_size=vcfg.mlp,
                hidden_act=vcfg.hidden_act,
                norm_eps=vcfg.eps,
                mesh_device=device,
            )
            for _ in range(vcfg.layers)
        )
        self.post_layernorm = LayerNorm(vcfg.hidden, norm_eps=vcfg.eps, mesh_device=device)
        self.projector = TtProjector(vcfg, pcfg, device=device)
        self._identity_rope: dict[int, tuple[ttnn.Tensor, ttnn.Tensor]] = {}

    @staticmethod
    def convert_state(visual: dict, projector: dict) -> dict:
        """Checkpoint `vlm.model.visual.*` but the position table / `vlm.model.projector.*` tensors, prefixes stripped ->
        this module's keys; each block's q/k/v projections are fused into `qkv`."""
        out = {f"projector.{k}": v for k, v in projector.items()}
        renames = {
            "layer_norm1.": "norm1.",
            "layer_norm2.": "norm2.",
            "self_attn.out_proj.": "attn.proj.",
            "mlp.fc1.": "mlp.linear_fc1.",
            "mlp.fc2.": "mlp.linear_fc2.",
        }
        for key, value in visual.items():
            if key.startswith("embeddings.patch_embedding."):
                out["patch_embed.proj." + key.removeprefix("embeddings.patch_embedding.")] = value
            elif key.startswith("post_layernorm."):
                out[key] = value
            elif key.startswith("encoder.layers."):
                index, rest = key.removeprefix("encoder.layers.").split(".", 1)
                if rest.startswith(("self_attn.q_proj.", "self_attn.k_proj.", "self_attn.v_proj.")):
                    continue
                for old, new in renames.items():
                    if rest.startswith(old):
                        out[f"blocks.{index}.{new}{rest.removeprefix(old)}"] = value
                        break
                else:
                    raise KeyError(f"unhandled vision checkpoint key {key!r}")
            else:
                raise KeyError(f"unhandled vision checkpoint key {key!r}")

        layers = {key.split(".")[2] for key in visual if key.startswith("encoder.layers.")}
        for index in layers:
            prefix = f"encoder.layers.{index}.self_attn."
            for kind in ("weight", "bias"):
                out[f"blocks.{index}.attn.qkv.{kind}"] = torch.cat(
                    [visual[f"{prefix}{proj}_proj.{kind}"] for proj in ("q", "k", "v")], dim=0
                )
        return out

    @classmethod
    def from_checkpoint(cls, cfg: Alpamayo2EdgeConfig, *, device: ttnn.Device) -> TtVisionTower:
        """The tower at `cfg.vision.layers`, with `vlm.model.visual.*` and `vlm.model.projector.*` loaded."""
        visual = load_weights(cfg.model_dir, "vlm.model.visual.", num_layers=cfg.vision.layers)
        projector = load_weights(cfg.model_dir, "vlm.model.projector.")
        tower = cls(cfg.vision, cfg.projector, pos_table=visual.pop(POS_EMBED_KEY), device=device)
        tower.load_torch_state_dict(cls.convert_state(visual, projector))
        return tower

    def forward(self, patches: ttnn.Tensor, grid_thw: torch.Tensor) -> ttnn.Tensor:
        """`[N, 768]` patches of the images `grid_thw` `[I, 3]` describes -> `[N // merge**2, out]` tokens.

        Each image attends within itself.
        """
        x = ttnn.add(self.patch_embed.forward(patches), self.pos_embeds.get(grid_thw))
        rows = x.shape[-2]
        if rows not in self._identity_rope:
            self._identity_rope[rows] = identity_rope(rows, device=self.device, head_dim=self.head_dim)
        cu_seqlens = vision_cu_seqlens(grid_thw)
        for block in self.blocks:
            x = block.forward(x, pos_embeds=self._identity_rope[rows], cu_seqlens=cu_seqlens)
        return self.projector.forward(self.post_layernorm.forward(x))
