# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.norm import TtLocalRmsNorm
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.projection import projection_compute_config, upload_projection
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import TtV41RoPE

# Five token tiles by 40 latent tiles. Multicast over 5 rows of 10 cores.
_WQ_A_160 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
    compute_with_storage_grid_size=(11, 10),
    in0_block_w=16,
    out_subblock_h=1,
    out_subblock_w=4,
    per_core_M=1,
    per_core_N=4,
    transpose_mcast=False,
    fuse_batch=False,
)


class TtV41Query(LightweightModule):
    """Local Flash attention projections from decoded checkpoint matrices in [out, in] order."""

    def __init__(
        self,
        device: ttnn.MeshDevice,
        *,
        wq_a: torch.Tensor,
        q_norm: torch.Tensor,
        wq_b: torch.Tensor,
        norm_eps: float,
        local_rows: int | None = None,
    ) -> None:
        if wq_a.ndim != 2 or wq_b.ndim != 2 or wq_b.shape[1] != wq_a.shape[0] or q_norm.shape != (wq_a.shape[0],):
            raise ValueError("Expected a common latent width for both projections and query normalization")
        if not wq_b.shape[0] or wq_b.shape[0] % 512:
            raise ValueError("Expected whole 512-channel Flash attention heads")
        self.heads = wq_b.shape[0] // 512
        self.norm = TtLocalRmsNorm(device, weight=q_norm.bfloat16(), norm_eps=norm_eps)

        packed = local_rows == 160 and wq_a.shape == (1280, 5120) and wq_b.shape == (32768, 1280)
        dtype = ttnn.bfloat8_b if packed else ttnn.bfloat16
        self.wq_a = upload_projection(device, wq_a, dtype=dtype)
        self.wq_b = upload_projection(device, wq_b, dtype=dtype)
        self.compute = projection_compute_config(weight_dtype=dtype)

    def forward(
        self, x: ttnn.Tensor, rope: TtV41RoPE, *, row_major_output: bool = False
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Return the indexer's [1,1,S,rank] latent and rotated [1,heads,S,512] attention queries."""
        if (
            len(x.shape) != 4
            or tuple(x.shape)[:2] != (1, 1)
            or x.shape[-1] != self.wq_a.shape[0]
            or x.dtype != ttnn.bfloat16
        ):
            raise ValueError("Expected BF16 attention input [1,1,tokens,hidden]")
        if self.wq_a.dtype == ttnn.bfloat8_b and x.shape[2] != 160:
            raise ValueError("Packed Flash query expects 160 local rows")
        program = _WQ_A_160 if x.shape[2] == 160 and tuple(self.wq_a.shape) == (5120, 1280) else None
        latent = self.norm(
            ttnn.matmul(x, self.wq_a, dtype=ttnn.bfloat16, program_config=program, compute_kernel_config=self.compute)
        )
        q = ttnn.matmul(latent, self.wq_b, dtype=ttnn.bfloat16, compute_kernel_config=self.compute)
        if self.wq_b.dtype == ttnn.bfloat8_b:
            # The rotary reader can split the 64 heads directly from the tiled WQ-B result.
            return latent, rope.forward(q, input_heads_per_group=self.heads, row_major_output=row_major_output)
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            q, num_heads=self.heads, num_kv_heads=0, transpose_k_heads=False
        )
        q = rope.forward(q)
        return latent, ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT) if row_major_output else q
