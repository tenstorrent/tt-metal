# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the vision-tower PCC tests."""

from __future__ import annotations

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tests.common import pcc
from models.demos.pplx_embed_v2_context.tt.vision.inputs import pack_patches, unpack_patches

# Test image sets (names from reference/hf_vision_reference.py TEST_IMAGES). Patch counts after the
# model's processor (min_pixels 16384, max_pixels 1800000): 64, 1024, 3400, 6936, 1200 + 64.
VISION_SETS = {
    "min_pixels": ["min_pixels"],  # 28x28 -> 128x128, grid 8x8
    "dog_512": ["dog_512"],  # 512x512, grid 32x32
    "page_800x1100": ["page_800x1100"],  # rendered text page, grid 68x50
    "max_pixels": ["max_pixels"],  # 2048x1365 -> 1632x1088 (1.78 Mpx), grid 68x102
    "batch2": ["cat_640x480", "ocr_248x76"],  # 2 images, grids 30x40 and 4x16 (block-diagonal attention)
}


def to_device_patches(x: torch.Tensor, segments, device, dtype=ttnn.float32) -> ttnn.Tensor:
    """Host [sum n_i, D] (HF packed order) -> device [1, 1, n_pad, D] TILE in the VisionInputs layout."""
    return ttnn.from_torch(pack_patches(x.float(), segments), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def from_device_patches(t: ttnn.Tensor, segments) -> torch.Tensor:
    return unpack_patches(ttnn.to_torch(t).float(), segments)


def token_metrics(tt: torch.Tensor, ref: torch.Tensor) -> dict:
    """tt/ref [n, D]: PCC, per-token cosine (min / p1 / median) and cosine of the mean-pooled tokens."""
    tt, ref = tt.double(), ref.double()
    cos = torch.nn.functional.cosine_similarity(tt, ref, dim=-1)
    return {
        "pcc": pcc(tt, ref),
        "token_cos_min": cos.min().item(),
        "token_cos_p1": torch.quantile(cos, 0.01).item() if cos.numel() > 1 else cos.min().item(),
        "token_cos_p50": cos.median().item(),
        "pooled_cos": torch.nn.functional.cosine_similarity(tt.mean(0), ref.mean(0), dim=0).item(),
    }


def format_token_metrics(m: dict) -> str:
    return (
        f"pcc={m['pcc']:.6f} token_cos min={m['token_cos_min']:.4f} p1={m['token_cos_p1']:.4f} "
        f"p50={m['token_cos_p50']:.6f} pooled_cos={m['pooled_cos']:.7f}"
    )


def layer_norm_ref(x: torch.Tensor, state: dict, name: str, eps: float = 1e-6) -> torch.Tensor:
    """HF nn.LayerNorm in fp32 from the checkpoint tensors (inputs for isolated sub-layer tests)."""
    return torch.nn.functional.layer_norm(
        x.float(), (x.shape[-1],), state[f"{name}.weight"], state[f"{name}.bias"], eps
    )
