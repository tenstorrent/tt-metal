# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Local DeepSeek V4.1 prefill rotations."""

from collections.abc import Mapping

import torch

import ttnn
from models.demos.deepseek_v3.reference.modeling_deepseek import yarn_find_correction_range, yarn_linear_ramp_mask
from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat, rotary_tables

_ROTARY_DIM = 64


class FlashAngles:
    """Share one set of absolute positions across local query, KV and output heads.

    Pass rope_theta without scaling for sliding-only layers. All rotations in a
    compression layer use compress_rope_theta and the text config's rope_scaling.
    Positions are token offsets, including for rows sampled at a compression stride.
    """

    def __init__(
        self,
        device: ttnn.MeshDevice,
        capacity: int,
        *,
        theta: float,
        scaling: Mapping[str, float | str] | None = None,
    ) -> None:
        self.capacity = capacity
        # Unscaled sliding layers skip the blend entirely. Even factor 1
        # can round a blended FP32 frequency differently at long positions.
        freq = 1.0 / (theta ** (torch.arange(0, _ROTARY_DIM, 2, dtype=torch.float32) / _ROTARY_DIM))
        if scaling is not None:
            if scaling["rope_type"] != "yarn":
                raise ValueError("V4.1 compression requires YaRN scaling")
            low, high = yarn_find_correction_range(
                scaling["beta_fast"],
                scaling["beta_slow"],
                _ROTARY_DIM,
                theta,
                scaling["original_max_position_embeddings"],
            )
            smooth = 1 - yarn_linear_ramp_mask(low, high, _ROTARY_DIM // 2)
            # Flash divides after the reciprocal. MLA scales the denominator
            # first, which can change the low bits for non-power-of-two factors.
            freq = freq / scaling["factor"] * (1 - smooth) + freq * smooth

        # Row-major position table. A single gather fetches both halves,
        # and clamping keeps the UINT32_MAX padding sentinel in range.
        cos, sin = rotary_tables(freq, capacity, interleave=True)
        self.table = ttnn.from_torch(
            torch.cat([cos, sin], dim=-1),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        self.transform = ttnn.from_torch(
            get_rot_transformation_mat(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )

    def __call__(self, positions, *, stride=1):
        ids = ttnn.minimum(positions, self.capacity - 1)
        trig = ttnn.unsqueeze_to_4D(ttnn.embedding(ids, self.table, layout=ttnn.TILE_LAYOUT))
        if stride == 2:
            # A pair shares the absolute position of its first token.
            trig = ttnn.reshape(trig, (1, 1, trig.shape[-2] // 2, 256))[..., :128]
        elif stride != 1:
            raise ValueError("Expected a Flash compression stride of one or two")
        return TtV41RoPE(trig, self.transform)


class TtV41RoPE:
    def __init__(self, trig, transform):
        self._rows = trig.shape[-2]
        self._cos = trig[..., :64]
        self._sin = trig[..., 64:]
        self._transform = transform

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        input_heads_per_group: int = 1,
        row_major_output: bool = False,
        round_bfp4: bool = False,
    ) -> ttnn.Tensor:
        """Split packed heads and rotate adjacent pairs in each head's last 64 channels."""
        return self._rotate(
            x,
            inverse=False,
            heads_per_group=input_heads_per_group,
            row_major_output=row_major_output,
            round_bfp4=round_bfp4,
        )

    def inverse(
        self,
        x: ttnn.Tensor,
        *,
        memory_config: ttnn.MemoryConfig | None = None,
        output_heads_per_group: int = 1,
        pack_bfp8: bool = False,
    ) -> ttnn.Tensor:
        """Undo rotation and optionally group heads for the output projection."""
        return self._rotate(
            x, inverse=True, heads_per_group=output_heads_per_group, memory_config=memory_config, pack_bfp8=pack_bfp8
        )

    def _rotate(
        self,
        x: ttnn.Tensor,
        *,
        inverse: bool,
        heads_per_group: int,
        memory_config: ttnn.MemoryConfig | None = None,
        row_major_output: bool = False,
        pack_bfp8: bool = False,
        round_bfp4: bool = False,
    ) -> ttnn.Tensor:
        batch, _, rows, width = x.shape
        if heads_per_group < 1 or (not inverse and width % heads_per_group):
            raise ValueError("Expected a positive packing factor and whole heads")
        if not inverse:
            width //= heads_per_group
        if batch != 1 or rows != self._rows or width not in (128, 512):
            raise ValueError(f"Expected [1, heads, {self._rows}, 128 or 512], got {x.shape}")
        split = width - _ROTARY_DIM
        # Each chip already gathered its own angle rows by absolute position.
        # A zero offset reads them from row zero on every chip while the
        # indexed kernel copies the non-rotary prefix to the output.
        return ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            x,
            self._cos,
            ttnn.neg(self._sin) if inverse else self._sin,
            self._transform,
            kv_actual_global=0,
            cluster_axis=0,
            rotary_dim=_ROTARY_DIM,
            rotary_offset=split,
            input_heads_per_group=1 if inverse else heads_per_group,
            output_heads_per_group=heads_per_group if inverse else 1,
            memory_config=memory_config,
            row_major_output=row_major_output,
            pack_bfp8=pack_bfp8,
            round_bfp4=round_bfp4,
        )
