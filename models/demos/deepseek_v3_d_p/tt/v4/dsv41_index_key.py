# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Local DeepSeek V4.1 index keys."""

from collections.abc import Mapping

import torch

import ttnn

from .dsv41_checkpoint import PrefillCheckpoint
from .dsv41_compressed_kv import CompressedKV
from .dsv41_roles import PrefillRole
from .norm import TtLocalRmsNorm
from .rope import TtV41RoPE


class TtIndexKey:
    """Project the shared pre-RoPE latent at a KV source, including the final KV head."""

    def __init__(
        self, device: ttnn.MeshDevice, checkpoint: PrefillCheckpoint, role: PrefillRole, text_config: Mapping
    ) -> None:
        if not role.writes_compressed_kv:
            raise ValueError("Expected a compressed KV source layer")
        self.device = device
        self.ratio = role.compress_ratio
        self.theta = text_config["compress_rope_theta"]
        self.scaling = text_config["rope_scaling"]
        prefix = f"layers.{role.layer_id}.attn.indexer."
        weights = checkpoint.load(prefix + "wk.weight", prefix + "k_norm.weight")
        wk, norm = weights[prefix + "wk.weight"], weights[prefix + "k_norm.weight"]
        if text_config["index_head_dim"] != 128 or wk.shape != (128, 512) or norm.shape != (128,):
            raise ValueError("Expected index projection [128, 512] and RMSNorm [128]")
        self.wk = ttnn.from_torch(wk.T.contiguous(), device=device, layout=ttnn.TILE_LAYOUT)
        self.norm = TtLocalRmsNorm(device, weight=norm, norm_eps=text_config["rms_norm_eps"])
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def forward(self, compressed: CompressedKV) -> ttnn.Tensor | None:
        """BF16 [rows, 128] before score or storage quantization, absent for an incomplete group."""
        positions, latent = compressed.positions, compressed.latent
        rows = len(positions)
        if not rows and latent is None:
            return None
        if not rows or positions.step != self.ratio or positions.start % self.ratio:
            raise ValueError("Expected absolute first-token positions at the source compression stride")
        if (
            latent is None
            or latent.shape != (rows, 512)
            or latent.dtype != ttnn.bfloat16
            or latent.layout != ttnn.TILE_LAYOUT
        ):
            raise ValueError("Expected tiled BF16 latent [rows, 512]")
        projected = ttnn.matmul(latent, self.wk, dtype=ttnn.bfloat16, compute_kernel_config=self.compute)
        keys = self.norm(projected)
        rope = TtV41RoPE(self.device, torch.tensor(positions), theta=self.theta, scaling=self.scaling)
        return ttnn.reshape(rope.forward(ttnn.reshape(keys, (1, 1, rows, 128))), (rows, 128))
