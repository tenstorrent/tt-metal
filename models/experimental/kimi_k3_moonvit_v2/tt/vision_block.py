# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Encoder block: `MoonViTEncoderLayer` in the reference.

x + attention(norm0(x)), then + mlp(norm1(x)). The norms are RMSNorm without bias, eps
`config.norm_eps`. The reference keeps `wqkv` and `wo` on the block itself; here they live in
`attention`, and `_prepare_torch_state` moves the keys.

The residual stream (`x`, `h`, the output) is fp32; everything else stays bf16. The norms read it
and hand bf16 to the matmuls, and `wo` and `fc1` write fp32 for the adds. A bf16 residual would round
away small updates to large values, which costs end-to-end accuracy. It is in L1 or DRAM, by bucket
(`bucket_config.MemoryConfigs`).
"""

from __future__ import annotations

import torch

import ttnn

from .bucket_config import OpConfigs
from .model_config import MoonViTConfig, VisionParallel, linear_kernel_config
from .module import Module, rename_substate
from .rms_norm import RMSNorm
from .rope import RopeTensors
from .vision_attention import TT_Vision_Attention
from .vision_mlp import TT_Vision_MLP


class TT_Vision_Block(Module):
    def __init__(
        self,
        config: MoonViTConfig,
        *,
        mesh_device: ttnn.MeshDevice,
        parallel: VisionParallel,
        compute_kernel_config,
        ccl_slot: int = 0,
    ) -> None:
        """`compute_kernel_config` is for the norms; the four linears use `linear_kernel_config`. `ccl_slot`:
        see `TT_Vision_Attention`."""
        super().__init__()
        linear_config = linear_kernel_config(mesh_device)
        norm_kwargs = dict(
            eps=config.norm_eps,
            mesh_device=mesh_device,
            compute_kernel_config=compute_kernel_config,
            output_dtype=ttnn.bfloat16,
            # L1: wqkv and fc0 read it right after, and free it.
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        self.norm0 = RMSNorm(config.hidden_size, **norm_kwargs)
        self.norm1 = RMSNorm(config.hidden_size, **norm_kwargs)
        self.attention = TT_Vision_Attention(
            config,
            mesh_device=mesh_device,
            parallel=parallel,
            compute_kernel_config=linear_config,
            ccl_slot=ccl_slot,
        )
        self.mlp = TT_Vision_MLP(config, mesh_device=mesh_device, compute_kernel_config=linear_config)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "wqkv", "attention.wqkv")
        rename_substate(state, "wo", "attention.wo")

    def forward(self, x: ttnn.Tensor, rope: RopeTensors, logical_n: ttnn.Tensor, op_configs: OpConfigs) -> ttnn.Tensor:
        """[1, 1, rows, hidden_size] fp32 -> the same shape, fp32; rows are this device's shard of
        the padded, window-ordered sequence. `x` is freed after the first add: the caller hands it over. It may be
        in L1, which the MLP's tensors and circular buffers need."""
        attn = self.attention(self.norm0(x), rope, logical_n, op_configs)  # frees the norm's output
        h = ttnn.add(x, attn, dtype=ttnn.float32, memory_config=op_configs.memory_configs.post_attention_residual)
        ttnn.deallocate(x)
        ttnn.deallocate(attn)

        mlp = self.mlp(self.norm1(h), op_configs)  # frees the norm's output
        out = ttnn.add(h, mlp, dtype=ttnn.float32, memory_config=op_configs.memory_configs.residual)
        ttnn.deallocate(h)
        ttnn.deallocate(mlp)
        return out
