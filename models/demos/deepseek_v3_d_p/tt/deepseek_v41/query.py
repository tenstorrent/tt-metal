# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule

from .norm import TtLocalRmsNorm
from .projection import projection_compute_config, upload_banked_projection, upload_projection


class TtV41Query(LightweightModule):
    """Flash input projection shared by the window and attention heads."""

    def __init__(self, device, *, wq_a, q_norm, wq_b, wkv, kv_norm, norm_eps, index_owner):
        self.rank, hidden = wq_a.shape
        if wkv.shape != (512, hidden) or wq_b.shape[1] != self.rank or wq_b.shape[0] % 512:
            raise ValueError("Expected aligned query and window KV projections")
        self.heads = wq_b.shape[0] // 512
        self.index_owner = index_owner
        self.scale = 512**-0.5
        self.wq_kv = upload_projection(device, torch.cat((wq_a, wkv)), dtype=ttnn.bfloat8_b)
        self.compute = projection_compute_config(ttnn.MathFidelity.HiFi2)
        self.banked = tuple(wq_b.shape) == (32768, 1280)
        self.wq_b = (
            upload_banked_projection(device, wq_b)
            if self.banked
            else upload_projection(device, wq_b, dtype=ttnn.bfloat8_b)
        )
        gamma = q_norm.float() if index_owner else q_norm.float() * self.scale
        self.norm = TtLocalRmsNorm(device, weight=gamma, norm_eps=norm_eps)
        self.kv_norm = TtLocalRmsNorm(device, weight=kv_norm.float(), norm_eps=norm_eps)

    def forward(self, x, rope, *, row_major_output=False):
        fused = ttnn.matmul(
            ttnn.typecast(x, ttnn.bfloat8_b), self.wq_kv, dtype=ttnn.bfloat16, compute_kernel_config=self.compute
        )
        # Keep full norm precision until each consumer's rounding boundary.
        latent = self.norm(ttnn.typecast(fused[..., : self.rank], ttnn.float32))
        kv = rope.forward(self.kv_norm(fused[..., self.rank :]))
        index_latent = None
        if self.index_owner:
            latent = ttnn.typecast(latent, ttnn.bfloat16)
            index_latent = ttnn.typecast(latent, ttnn.bfloat8_b)
            latent = ttnn.multiply(latent, self.scale, dtype=ttnn.bfloat8_b)
        else:
            latent = ttnn.typecast(latent, ttnn.bfloat8_b)
        if self.banked:
            q = ttnn.experimental.deepseek_prefill.banked_projection(latent, self.wq_b)
            q = rope.forward(q, input_heads_per_group=self.heads, row_major_output=row_major_output)
        else:
            q = ttnn.matmul(latent, self.wq_b, dtype=ttnn.bfloat16, compute_kernel_config=self.compute)
            q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                q, num_heads=self.heads, num_kv_heads=0, transpose_k_heads=False
            )
            q = rope.forward(q, row_major_output=row_major_output)
        return index_latent, q, kv
