# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""SigLIP2 vision tower and patch-merger projector on device, composed from tt_dit vision modules.

The blocks are tt_dit `Qwen3VlVisionBlock`s. SigLIP2 has no rotary embedding, so they run with an identity RoPE
(cos=1, sin=0): the rotation becomes a no-op, and the q/k channel permutation the block applies at load
(`rope_permute_qk`) is the same on q and k, so q.k is unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

import ttnn
from models.experimental.alpamayo2_edge.common.config import Alpamayo2EdgeConfig, ProjectorConfig, VisionConfig
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tt.common import drop_unbuilt_layers, round_up
from models.experimental.alpamayo2_edge.tt.model_config import PROJECTOR_WEIGHT_DTYPE
from models.tt_dit.encoders.qwen3vl.vision_qwen3vl import Qwen3VlVisionBlock, Qwen3VlVisionPatchMerger
from models.tt_dit.encoders.vision import VisionPatchEmbed
from models.tt_dit.layers.linear import Linear
from models.tt_dit.layers.module import Module, ModuleList
from models.tt_dit.layers.normalization import LayerNorm
from models.tt_dit.utils.tensor import bf16_tensor

# Checkpoint key of the learned position grid, which `PosEmbedCache` takes on the host.
POS_EMBED_KEY = "embeddings.position_embedding.weight"


def vision_cu_seqlens(grid_thw: torch.Tensor) -> list[int]:
    """Cumulative patch counts delimiting each image or video frame in the packed sequence."""
    cu = [0]
    for t, h, w in grid_thw.tolist():
        for _ in range(t):
            cu.append(cu[-1] + h * w)
    return cu


def vision_position_embeddings(pos_weight: torch.Tensor, grid_thw: torch.Tensor, merge: int) -> torch.Tensor:
    """Resize the learned square position grid to each image and pack it in block-major 2x2 order, in fp32."""
    side = int(round(pos_weight.shape[0] ** 0.5))
    # Antialiased bilinear is only implemented for fp32 on CPU.
    grid = pos_weight.reshape(side, side, -1).permute(2, 0, 1).unsqueeze(0).float()

    chunks = []
    for t, h, w in grid_thw.tolist():
        resized = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        resized = resized.squeeze(0).permute(1, 2, 0)
        resized = resized.reshape(h // merge, merge, w // merge, merge, -1)
        resized = resized.transpose(1, 2).reshape(h * w, -1)
        chunks.append(resized.repeat(t, 1))
    return torch.cat(chunks, dim=0)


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

    @classmethod
    def from_checkpoint(cls, cfg: Alpamayo2EdgeConfig, *, device: ttnn.Device) -> PosEmbedCache:
        table = load_weights(cfg.model_dir, "vlm.model.visual." + POS_EMBED_KEY.removesuffix("weight"))["weight"]
        return cls(table, merge=cfg.vision.merge, device=device)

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

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """`[N, hidden]` -> `[N // merge**2, out]`."""
        group = self.spatial_merge_size**2
        if x.shape[-2] % group != 0:
            raise ValueError(f"{x.shape[-2]} rows are not a whole number of {group}-row merge groups")
        return super().forward(x)


class TtVisionTower(Module):
    """Patch embedding + position embedding, `vcfg.layers` SigLIP2 blocks, `post_layernorm` and the projector."""

    def __init__(self, vcfg: VisionConfig, pcfg: ProjectorConfig, *, device: ttnn.Device) -> None:
        super().__init__()
        self.device = device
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
        """Checkpoint `vlm.model.visual.*` / `vlm.model.projector.*` tensors, prefixes stripped -> this module's keys.

        The position table is not a device parameter; it feeds `PosEmbedCache` on the host and is skipped here.
        """
        out = {f"projector.{k}": v for k, v in projector.items()}
        renames = {
            "layer_norm1.": "norm1.",
            "layer_norm2.": "norm2.",
            "self_attn.out_proj.": "attn.proj.",
            "mlp.fc1.": "mlp.linear_fc1.",
            "mlp.fc2.": "mlp.linear_fc2.",
        }
        for key, value in visual.items():
            if key == POS_EMBED_KEY:
                continue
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
        tower = cls(cfg.vision, cfg.projector, device=device)
        visual = load_weights(cfg.model_dir, "vlm.model.visual.")
        tower.load_torch_state_dict(cls.convert_state(visual, load_weights(cfg.model_dir, "vlm.model.projector.")))
        return tower

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        super()._prepare_torch_state(state)
        drop_unbuilt_layers(state, "blocks.", len(self.blocks))

    def identity_rope(self, n: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        if n not in self._identity_rope:
            self._identity_rope[n] = identity_rope(n, device=self.device, head_dim=self.head_dim)
        return self._identity_rope[n]

    def embed(self, patches: ttnn.Tensor, pos_embeds: ttnn.Tensor) -> ttnn.Tensor:
        """`[N, 768]` patches -> `[N, hidden]` block input."""
        return ttnn.add(self.patch_embed.forward(patches), pos_embeds)

    def forward(self, patches: ttnn.Tensor, pos_embeds: ttnn.Tensor, cu_seqlens: Sequence[int]) -> ttnn.Tensor:
        """`[N, 768]` patches and `[N, hidden]` position embeddings -> `[N // merge**2, out]` tokens.

        `cu_seqlens` bounds one image per attention window.
        """
        x = self.embed(patches, pos_embeds)
        rope = self.identity_rope(x.shape[-2])
        for block in self.blocks:
            x = block.forward(x, pos_embeds=rope, cu_seqlens=cu_seqlens)
        return self.projector.forward(self.post_layernorm.forward(x))
