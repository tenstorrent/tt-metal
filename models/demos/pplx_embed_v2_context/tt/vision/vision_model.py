# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Vision tower (HF `Qwen3_5VisionModel`): patch embed + interpolated position embedding -> 12 blocks
with 2D rotary and block-diagonal attention per image -> patch merger to 1024-d.

Usage
  model = VisionModel.from_state_dict(load_vision_state_dict(snapshot), cfg, device)
  inputs = model.prepare_inputs(pixel_values, grid_thw)   # host: index tables, packing, upload
  merged = model(inputs)                                   # device only
  per_image = model.to_torch(merged, inputs)               # host readback: list of [n_i / 4, 1024]

Contract
  prepare_inputs(pixel_values [sum n_i, 1536] float, grid_thw [n_images, 3] int) -> VisionInputs
      pixel_values / grid_thw as returned by the model's prepare_images (Qwen3VLProcessor).
  forward(inputs, return_hidden=False) -> merged [1, 1, n_pad / 4, 1024] TILE float32
      (return_hidden=True: (merged, last block output [1, 1, n_pad, 768] float32)).
  embed(inputs) -> block-0 input [1, 1, n_pad, 768] float32 (patch embed + pos embed).
  No torch call, host transfer or host op happens inside embed / forward (fallback audit test).
"""

from __future__ import annotations

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.vision.block import VisionBlock
from models.demos.pplx_embed_v2_context.tt.vision.config import (
    VisionConfig,
    VisionPrecisionConfig,
    max_patches_per_image,
)
from models.demos.pplx_embed_v2_context.tt.vision.inputs import VisionInputs, build_vision_inputs, unpack_merged
from models.demos.pplx_embed_v2_context.tt.vision.linear import Linear
from models.demos.pplx_embed_v2_context.tt.vision.merger import PatchMerger
from models.demos.pplx_embed_v2_context.tt.vision.position import (
    DEFAULT_MAX_SIDE,
    InterpolatedPosEmbed,
    VisionRotaryEmbedding,
)
from models.demos.pplx_embed_v2_context.tt.weights import require, substate


class PatchEmbed(LightweightModule):
    """HF `Qwen3_5VisionPatchEmbed`: Conv3d(3, 768, kernel = stride = (2, 16, 16)) over one patch is a
    linear map of the flattened (C, T, P, P) patch: weight [768, 3, 2, 16, 16] -> [768, 1536].

    input : pixel patches [1, 1, N, 1536] TILE (patch_embed_input_dtype, default float32).
    output: [1, 1, N, 768] TILE float32 (with bias)."""

    def __init__(self, linear: Linear):
        super().__init__()
        self.linear = linear

    @classmethod
    def from_state_dict(cls, state, cfg: VisionConfig, device, precision, cache_dir=None) -> "PatchEmbed":
        w = require(state, "proj.weight", "patch_embed.")
        if tuple(w.shape) != (
            cfg.hidden_size,
            cfg.in_channels,
            cfg.temporal_patch_size,
            cfg.patch_size,
            cfg.patch_size,
        ):
            raise ValueError(f"unexpected patch_embed.proj.weight shape {tuple(w.shape)}")
        return cls(
            Linear.from_state_dict(
                state, "proj", device, precision, cache_dir, "patch_embed.", weight=w.reshape(cfg.hidden_size, -1)
            )
        )

    def load_device_weights(self) -> None:
        self.linear.load_device_weights()

    def forward(self, pixels: ttnn.Tensor) -> ttnn.Tensor:
        return self.linear(pixels)


class VisionModel(LightweightModule):
    def __init__(self, cfg, patch_embed, pos_embed, rotary, blocks, merger, precision, device, max_patches):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = patch_embed
        self.pos_embed = pos_embed
        self.rotary = rotary
        self.blocks = blocks
        self.merger = merger
        self.precision = precision
        self.device = device
        self.max_patches = max_patches

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        cfg: VisionConfig,
        device,
        precision: VisionPrecisionConfig | None = None,
        max_patches: int | None = None,
        max_side: int = DEFAULT_MAX_SIDE,
        cache_dir=None,
        num_blocks: int | None = None,
    ) -> "VisionModel":
        """state: vision tensors without the `visual.` prefix (load_vision_state_dict).
        max_patches: largest per-image (TILE-padded) patch count; default from max_pixels 1800000.
        max_side: rotary table rows (largest grid side in patches).
        num_blocks: build only the first num_blocks blocks (component tests); default cfg.depth."""
        precision = precision or VisionPrecisionConfig()
        max_patches = max_patches or max_patches_per_image(cfg)
        blocks = [
            VisionBlock.from_state_dict(
                substate(state, f"blocks.{i}"), cfg, device, precision, max_patches, cache_dir, f"blocks.{i}."
            )
            for i in range(cfg.depth if num_blocks is None else num_blocks)
        ]
        return cls(
            cfg=cfg,
            patch_embed=PatchEmbed.from_state_dict(substate(state, "patch_embed"), cfg, device, precision, cache_dir),
            pos_embed=InterpolatedPosEmbed.from_weight(require(state, "pos_embed.weight"), device, cache_dir),
            rotary=VisionRotaryEmbedding.from_config(cfg, device, max_side),
            blocks=blocks,
            merger=PatchMerger.from_state_dict(substate(state, "merger"), cfg, device, precision, cache_dir),
            precision=precision,
            device=device,
            max_patches=max_patches,
        )

    def load_device_weights(self) -> None:
        for m in (self.patch_embed, self.pos_embed, self.rotary, *self.blocks, self.merger):
            m.load_device_weights()

    # ---- host side ---------------------------------------------------------------------------
    def prepare_inputs(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> VisionInputs:
        return build_vision_inputs(
            self.device,
            pixel_values,
            grid_thw,
            self.cfg,
            self.max_patches,
            self.rotary.config.max_side,
            pixel_dtype=self.precision.patch_embed_input_dtype,
        )

    @staticmethod
    def to_torch(merged: ttnn.Tensor, inputs: VisionInputs) -> list[torch.Tensor]:
        return unpack_merged(ttnn.to_torch(merged).float(), inputs.segments)

    # ---- device forward ------------------------------------------------------------------------
    def embed(self, inputs: VisionInputs) -> ttnn.Tensor:
        self.load_device_weights()
        x = self.patch_embed(inputs.pixel_values)
        pe = self.pos_embed(inputs.pos_idx, inputs.pos_w)
        h = ttnn.add(x, pe, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(x)
        ttnn.deallocate(pe)
        return h

    def forward(self, inputs: VisionInputs, return_hidden: bool = False):
        self.load_device_weights()
        h = self.embed(inputs)
        cos, sin = self.rotary(inputs.rot_row, inputs.rot_col)
        for blk in self.blocks:
            h = blk(h, cos, sin, inputs, free_input=True)
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        merged = self.merger(h)
        if return_hidden:
            return merged, h
        ttnn.deallocate(h)
        return merged
