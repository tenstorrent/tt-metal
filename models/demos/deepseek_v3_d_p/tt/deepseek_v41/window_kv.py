# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.norm import TtLocalRmsNorm
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import TtV41RoPE


class TtV41WindowKV(LightweightModule):
    """Project local window rows from a decoded [512, hidden] checkpoint matrix."""

    def __init__(self, device: ttnn.MeshDevice, *, wkv: torch.Tensor, kv_norm: torch.Tensor, norm_eps: float) -> None:
        if wkv.ndim != 2 or wkv.shape[0] != 512 or not wkv.shape[1] or kv_norm.shape != (512,):
            raise ValueError("Expected window KV matrix [512, hidden] and norm vector [512]")
        self.norm = TtLocalRmsNorm(device, weight=kv_norm.bfloat16(), norm_eps=norm_eps)
        self.wkv = ttnn.from_torch(wkv.T.contiguous(), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def forward(self, x: ttnn.Tensor, rope: TtV41RoPE) -> ttnn.Tensor:
        """Return normalized and rotated [1, 1, tokens, 512] rows before window updates."""
        if (
            len(x.shape) != 4
            or tuple(x.shape)[:2] != (1, 1)
            or x.shape[-1] != self.wkv.shape[0]
            or x.dtype != ttnn.bfloat16
        ):
            raise ValueError("Expected BF16 attention input [1,1,tokens,hidden]")
        kv = ttnn.matmul(x, self.wkv, compute_kernel_config=self.compute)
        return rope.forward(self.norm(kv))
