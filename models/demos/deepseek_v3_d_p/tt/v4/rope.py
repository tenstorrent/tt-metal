# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Local DeepSeek V4.1 prefill rotations."""

from collections.abc import Mapping

import torch

import ttnn
from models.demos.deepseek_v3.reference.modeling_deepseek import yarn_find_correction_range, yarn_linear_ramp_mask
from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat

_ROTARY_DIM = 64


class TtV41RoPE:
    """Share one set of absolute positions across local query, KV and output heads.

    Pass rope_theta without scaling for sliding-only layers. All rotations in a
    compression layer use compress_rope_theta and the text config's rope_scaling.
    Positions are token offsets, including for rows sampled at a compression stride.
    """

    def __init__(
        self,
        device: ttnn.MeshDevice,
        positions: torch.Tensor,
        *,
        theta: float,
        scaling: Mapping[str, float | str] | None = None,
    ) -> None:
        if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64) or not positions.numel():
            raise ValueError("Expected a nonempty vector of integer token positions")
        if positions.min() < 0:
            raise ValueError("Absolute token positions must be nonnegative")
        self._rows = positions.numel()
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
            freq = freq / scaling["factor"] * (1 - smooth) + freq * smooth

        angles = torch.outer(positions.float(), freq).repeat_interleave(2, dim=-1)[None, None]

        def upload(value: torch.Tensor) -> ttnn.Tensor:
            return ttnn.from_torch(value, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

        self._cos = upload(angles.cos())
        self._sin = upload(angles.sin())
        self._transform = upload(get_rot_transformation_mat())

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Rotate adjacent pairs in the last 64 channels of [1, heads, tokens, 128 or 512]."""
        return self._rotate(x, self._sin)

    def inverse(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Undo the rotation before the output projection."""
        return self._rotate(x, ttnn.neg(self._sin))

    def _rotate(self, x: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        batch, heads, rows, width = x.shape
        if batch != 1 or rows != self._rows or width not in (128, 512):
            raise ValueError(f"Expected [1, heads, {self._rows}, 128 or 512], got {x.shape}")
        split = width - _ROTARY_DIM
        prefix = ttnn.slice(x, [0, 0, 0, 0], [batch, heads, rows, split])
        tail = ttnn.slice(x, [0, 0, 0, split], [batch, heads, rows, width])
        rotated = ttnn.experimental.rotary_embedding_llama(tail, self._cos, sin, self._transform, is_decode_mode=False)
        return ttnn.concat([prefix, rotated], dim=-1)
