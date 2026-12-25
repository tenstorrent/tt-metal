# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.projection import (
    projection_compute_config,
    upload_banked_projection,
    upload_projection,
)
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import TtV41RoPE

# Flash SP32 has five 32-row tiles per chip. Unpacked WO-A keeps eight groups separate
# on an 11 x 5 multicast grid. WO-B multicasts all five tile rows to 80 cores.
_WO_A_160 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
    compute_with_storage_grid_size=(11, 10),
    in0_block_w=16,
    out_subblock_h=1,
    out_subblock_w=3,
    per_core_M=1,
    per_core_N=3,
    transpose_mcast=False,
    fuse_batch=False,
)
_WO_B_160 = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
    compute_with_storage_grid_size=(11, 10),
    in0_block_w=4,
    out_subblock_h=1,
    out_subblock_w=2,
    per_core_M=5,
    per_core_N=2,
    fuse_batch=False,
    mcast_in0=True,
)


class TtV41Output(LightweightModule):
    """Local Flash attention output with decoded checkpoint matrices in [out, in] order."""

    def __init__(
        self,
        device: ttnn.MeshDevice,
        *,
        wo_a: torch.Tensor,
        wo_b: torch.Tensor,
        o_groups: int,
        local_rows: int | None = None,
    ) -> None:
        if (
            wo_a.ndim != 2
            or wo_b.ndim != 2
            or not wo_a.numel()
            or not wo_b.numel()
            or o_groups <= 0
            or wo_a.shape[0] % o_groups
            or wo_a.shape[1] % 512
            or wo_a.shape[0] != wo_b.shape[1]
        ):
            raise ValueError("Expected wo_a [groups * rank, heads_per_group * 512] and wo_b [hidden, groups * rank]")
        self.groups = o_groups
        self.heads = o_groups * (wo_a.shape[1] // 512)

        # Serving fixes the row count before upload. Keep just one weight copy.
        self._flash_shape = o_groups == 8 and wo_a.shape == (8192, 4096) and wo_b.shape == (5120, 8192)
        packed = local_rows == 160 and self._flash_shape
        dtype = ttnn.bfloat8_b if packed else ttnn.bfloat16
        grouped = wo_a.unflatten(0, (o_groups, -1))[None]
        self.wo_a = upload_banked_projection(device, grouped) if packed else upload_projection(device, grouped)
        self.wo_b = upload_projection(device, wo_b, dtype=dtype)
        self.compute = projection_compute_config(ttnn.MathFidelity.HiFi2 if packed else ttnn.MathFidelity.HiFi4)

    def forward(self, x: ttnn.Tensor, rope: TtV41RoPE) -> ttnn.Tensor:
        """Project [1, heads, tokens, 512] SDPA output to [1, 1, tokens, hidden]."""
        if len(x.shape) != 4 or tuple(x.shape)[:2] != (1, self.heads) or x.shape[-1] != 512 or x.dtype != ttnn.bfloat16:
            raise ValueError(f"Expected BF16 [1, {self.heads}, tokens, 512] SDPA output")
        rows = x.shape[2]
        tuned = rows == 160 and self._flash_shape
        if self.wo_a.dtype == ttnn.bfloat8_b and not tuned:
            raise ValueError("Packed Flash output expects 160 local rows")
        scratch = ttnn.L1_MEMORY_CONFIG if tuned else None
        if tuned:
            # Write each group of eight rotated heads directly to its WO-A input in L1.
            x = rope.inverse(
                x,
                memory_config=scratch,
                output_heads_per_group=self.heads // self.groups,
                pack_bfp8=self.wo_a.dtype == ttnn.bfloat8_b,
            )
        else:
            x = rope.inverse(x)
            x = ttnn.reshape(x, (self.groups, self.heads // self.groups, rows, 512))
            x = ttnn.experimental.nlp_concat_heads(x, runtime_rows=False)
            x = ttnn.reshape(x, (1, self.groups, rows, self.heads // self.groups * 512))
        if self.wo_a.dtype == ttnn.bfloat8_b:
            merged = ttnn.experimental.deepseek_prefill.banked_projection(x, self.wo_a, dtype=x.dtype)
        else:
            x = ttnn.matmul(
                x,
                self.wo_a,
                dtype=ttnn.bfloat16,
                program_config=_WO_A_160 if tuned else None,
                compute_kernel_config=self.compute,
                memory_config=scratch,
            )
            merged = ttnn.experimental.nlp_concat_heads(x, runtime_rows=tuned)
        return ttnn.matmul(
            merged,
            self.wo_b,
            dtype=ttnn.bfloat16,
            program_config=_WO_B_160 if tuned else None,
            compute_kernel_config=self.compute,
        )
