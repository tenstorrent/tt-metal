# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Wire decoders shared by the prefill producer and per-model state checks."""

import numpy as np
import torch


def decode_bfp8_chunk(raw: bytes, head_dim: int, *, pages: int = 1) -> torch.Tensor:
    """Decode consecutive 32-token bands of tiled BFP8_B keys to FP32."""
    TILE = 32
    n_tiles = pages * (head_dim // TILE)
    raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_tiles, 1088)

    exponents = raw_u8[:, :64].astype(np.int32).reshape(n_tiles, 4, 16)
    mantissas = raw_u8[:, 64:].reshape(n_tiles, 4, 16, 16)
    signs = (mantissas >> 7).astype(np.int32)
    magnitude = (mantissas & 0x7F).astype(np.float32)
    scale = np.exp2((exponents - 133).astype(np.float32))[..., None]
    values = np.where(signs > 0, -(magnitude * scale), magnitude * scale)

    # Each page holds one 32-row band, with tiles ordered across the head dimension.
    by_face = values.reshape(pages, -1, 2, 2, 16, 16)
    decoded = by_face.transpose(0, 2, 4, 1, 3, 5).reshape(pages * TILE, head_dim)
    return torch.from_numpy(np.ascontiguousarray(decoded))


_SCALED_FP8_LATENT_DIM = 512
_SCALED_FP8_SCALE_BLOCK = 128
_SCALED_FP8_NUM_SCALES = _SCALED_FP8_LATENT_DIM // _SCALED_FP8_SCALE_BLOCK
_SCALED_FP8_ROPE_DIM = 64
_SCALED_FP8_SCALE_OFFSET = _SCALED_FP8_LATENT_DIM
_SCALED_FP8_ROPE_OFFSET = _SCALED_FP8_SCALE_OFFSET + _SCALED_FP8_NUM_SCALES * 4
SCALED_FP8_ROW_BYTES = {
    _SCALED_FP8_LATENT_DIM: _SCALED_FP8_ROPE_OFFSET,
    _SCALED_FP8_LATENT_DIM + _SCALED_FP8_ROPE_DIM: _SCALED_FP8_ROPE_OFFSET + _SCALED_FP8_ROPE_DIM * 2,
}


def decode_scaled_fp8_kv_rows(rows: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Decode a scaled FP8 latent with optional BF16 RoPE, ignoring DRAM alignment padding."""
    if head_dim not in SCALED_FP8_ROW_BYTES or rows.shape[-1] < SCALED_FP8_ROW_BYTES[head_dim]:
        raise ValueError(f"Invalid packed scaled-FP8 KV width {rows.shape[-1]} for head_dim {head_dim}")

    latent = rows[:, :_SCALED_FP8_SCALE_OFFSET].contiguous().view(torch.float8_e4m3fn).float()
    scales = (
        rows[:, _SCALED_FP8_SCALE_OFFSET:_SCALED_FP8_ROPE_OFFSET]
        .contiguous()
        .view(torch.float32)
        .reshape(-1, _SCALED_FP8_NUM_SCALES)
    )
    latent = latent * scales.repeat_interleave(_SCALED_FP8_SCALE_BLOCK, dim=-1)
    if head_dim == _SCALED_FP8_LATENT_DIM:
        return latent
    rope = (
        rows[:, _SCALED_FP8_ROPE_OFFSET : SCALED_FP8_ROW_BYTES[head_dim]]
        .contiguous()
        .view(torch.bfloat16)
        .reshape(-1, _SCALED_FP8_ROPE_DIM)
        .float()
    )
    return torch.cat((latent, rope), dim=-1)
