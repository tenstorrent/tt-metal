# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host vision tower of an image request (V2, D-326): the 27-block Qwen3-VL-style tower (hidden 1152, 16 x 72, merger -> 2048, no deepstack) on CPU, 333 ``model.visual.*`` tensors.

``VisionTowerReference`` (qwen38_flash_next, fp32, naive ``[heads, n, n]`` scores per segment) with the attention replaced by ``scaled_dot_product_attention`` per image (memory-safe at 16,384
patches) and the weights / matmuls in ``dtype`` (bf16 default: the residual stream stays fp32; HF-twin noise floor vs fp32 = PCC 0.998 [M, VISION_PLAN d]).  ``encode`` returns the bf16
``[N, 2048]`` features ``vision.build`` wants.  Golden + fallback path: per image 0.3 s (64 tokens) / 2 s (300) / 13 s (1,024) at 2 threads [M]; the shipped 4,096-token cap needs the device tower (V3).

    enc = VisionEncoder.load(snapshot_dir)                    # once at boot: 0.9 GB bf16
    feats = enc.encode(pixel_values, image_grid_thw)         # bf16 [sum(t*h*w) / 4, 2048], <= ``threads`` intra-op threads (restored afterwards)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen38_flash_next.vision_reference import (
    VisionTowerConfig,
    VisionTowerReference,
    apply_rotary,
)

PREFIX = "model.visual."
CONFIG = VisionTowerConfig(out_hidden_size=2048)  # the Qwen4 checkpoint: same tower as the 3.8 one, merger out 2048


class VisionEncoder(VisionTowerReference):
    def __init__(self, state, *, dtype=torch.bfloat16, threads: int = 2, config: VisionTowerConfig = CONFIG):
        super().__init__(state, config)  # fp32 copies (transient when dtype is lower)
        self.dtype, self.threads = dtype, threads
        if dtype != torch.float32:
            self.weights = {k: v.to(dtype) for k, v in self.weights.items()}
            self.patch_matrix = self.weights["patch_embed.proj.weight"].reshape(config.hidden_size, config.patch_dim)

    @classmethod
    def load(cls, root, **kw) -> "VisionEncoder":
        """From a checkpoint dir (``config.json`` + ``model.safetensors.index.json`` + the shards that hold ``model.visual.*``: 11, 31, 32, 33); nothing else is read."""
        ck = Qwen4Checkpoint(root)
        names = ck.names_with_prefix(PREFIX)
        return cls({n[len(PREFIX) :]: ck.tensor(n) for n in names}, **kw)

    def _linear(self, x, name):
        return F.linear(x.to(self.dtype), self.weights[name + ".weight"], self.weights[name + ".bias"])

    def _norm(self, x, name):
        return F.layer_norm(
            x.to(self.dtype),
            (x.shape[-1],),
            self.weights[name + ".weight"],
            self.weights[name + ".bias"],
            self.config.layer_norm_eps,
        )

    def patch_embed(self, pixel_patches):
        if pixel_patches.ndim != 2 or pixel_patches.shape[1] != self.config.patch_dim:
            raise ValueError(f"pixel patches must be [N, {self.config.patch_dim}], got {tuple(pixel_patches.shape)}")
        return F.linear(pixel_patches.to(self.dtype), self.patch_matrix, self.weights["patch_embed.proj.bias"])

    def attention(self, index, normed, cos, sin, segments):
        """Same maths as the reference (rotary in fp32, scale head_dim ** -0.5, full attention inside each segment); SDPA instead of materialised scores."""
        c, prefix, n = self.config, f"blocks.{index}.attn.", normed.shape[0]
        q, k, v = self._linear(normed, prefix + "qkv").reshape(n, 3, c.num_heads, c.head_dim).unbind(1)
        q, k = (apply_rotary(x.float(), cos, sin).to(self.dtype) for x in (q, k))
        q, k, v = (x.transpose(0, 1) for x in (q, k, v))  # [heads, n, head_dim]
        out = torch.empty_like(q)
        for start, end in segments:
            out[:, start:end] = F.scaled_dot_product_attention(
                q[None, :, start:end], k[None, :, start:end], v[None, :, start:end]
            )[
                0
            ]  # 4-D: the CPU flash kernel (3-D falls back to the math path, 3x slower)
        return self._linear(out.transpose(0, 1).reshape(n, c.hidden_size), prefix + "proj")

    def encode(self, pixel_values: torch.Tensor, image_grid_thw) -> torch.Tensor:
        """``pixel_values`` ``[N_patches, patch_dim]`` + ``image_grid_thw`` ``[n_images, 3]`` (the processor's outputs) -> bf16 features ``[N_patches / 4, 2048]`` in image order."""
        grid = torch.as_tensor(image_grid_thw, dtype=torch.int64).reshape(-1, 3)
        prev = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            return self.forward(pixel_values, grid).to(torch.bfloat16)
        finally:
            torch.set_num_threads(prev)
