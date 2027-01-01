# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The part of the model's configuration that host prep needs, without ttnn.

`HostConfig` holds the architecture and the processor's limits; its defaults are the Kimi-K3 `vision_config`, and
`from_hf_config` reads the same fields from a checkpoint's `config.json`. `model_config.MoonViTConfig` adds the
buckets, which only the device side uses. The constants here are the sizes both sides share.

This module imports no ttnn, and neither does the host prep that uses it (`image_prep.py`, `video_prep.py`,
`host_fill.py`): the encoder service prepares media in processes that may have none (`service/media.py`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


# The largest grid the processor can produce for any image size: 510x132, from a 1889x7377 image.
# `in_patch_limit` is not a hard cap on it: the processor applies the limit to the image's whole
# patches before the resize, which rounds them down, and pads to 28 px after it.
MAX_PROCESSOR_PATCHES = 67320
# Video: the processor resizes each frame to `in_patch_limit_each_frame` (`video_prep.py`)
# and the encoder attends over chunks of `temporal_merge_kernel_size` frames at once, so one chunk is one
# sequence. The largest frame grid is 496x36, from a 489x7081 frame (found by searching every frame size
# up to 20,000 px a side; rounded down and padded as above), so the largest chunk, 71,424 patches, is
# larger than the largest image.
TEMPORAL_MERGE_KERNEL_SIZE = 4
MAX_FRAME_PATCHES = 17856
MAX_CHUNK_PATCHES = TEMPORAL_MERGE_KERNEL_SIZE * MAX_FRAME_PATCHES  # 71,424
# The layout the model targets: a padded sequence split over a ring of RING_SIZE chips.
RING_SIZE = 4
TILE_SIZE = 32  # rows and columns of a tile
# Default `HostConfig.merge_kernel_size`.
MERGE_KERNEL_SIZE = (2, 2)
ALL_FRAME_COUNTS = tuple(range(1, TEMPORAL_MERGE_KERNEL_SIZE + 1))


def bucket_length_multiple(
    frame_counts: tuple[int, ...],
    sp_factor: int = RING_SIZE,
    merge_area: int = MERGE_KERNEL_SIZE[0] * MERGE_KERNEL_SIZE[1],
) -> int:
    """What the length of a bucket that serves grids of `frame_counts` frames must be a multiple of: each of
    `sp_factor` chips' share is then a whole number of 32-row tiles after the merge of t frames of 2x2 windows
    (`TT_Patch_Merger`), for every t."""
    return sp_factor * merge_area * TILE_SIZE * math.lcm(*frame_counts)


# The length of the longest bucket (`bucket_config.BUCKETS`): the largest image or video chunk, rounded up to
# a length that serves every frame count.
_ALL_FRAMES_MULTIPLE = bucket_length_multiple(ALL_FRAME_COUNTS)  # 6,144
LONGEST_BUCKET_LENGTH = (
    math.ceil(max(MAX_PROCESSOR_PATCHES, MAX_CHUNK_PATCHES) / _ALL_FRAMES_MULTIPLE) * _ALL_FRAMES_MULTIPLE
)  # 73,728
# The processor's `in_patch_limit` (`preprocessor_config.json`).
IN_PATCH_LIMIT = 65536


@dataclass(frozen=True)
class HostConfig:
    """The architecture and the processor's limits; the defaults are Kimi-K3's."""

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 27
    num_attention_heads: int = 12
    qkv_hidden_size: int = 1536
    in_channels: int = 3
    patch_size: int = 14
    pos_emb_interpolation_mode: str = "bilinear"
    attn_bias: bool = False
    linear_bias: bool = False
    patch_embed_proj_bias: bool = False
    # `init_pos_emb_time`: the frames of the fixed sin-cos time embedding, and so the most frames one grid
    # (a video chunk) can have.
    pos_emb_time: int = 4
    rope_theta: float = 10000.0
    # Upstream norms use nn.RMSNorm(eps=None). PyTorch then computes the norm in float32 and takes float32's
    # epsilon, also on bf16 activations: 2^-23, not finfo(bf16).eps.
    norm_eps: float = 2.0**-23
    # Processor (`preprocessor_config.json`): `patch_limit_on_one_side` (also the RoPE table size) and
    # `in_patch_limit`, which only sets the resize (`image_prep.resize_plan`).
    max_side_patches: int = 512
    in_patch_limit: int = IN_PATCH_LIMIT
    # The most patches one grid may have; a grid over it is rejected. The default holds every grid the processor
    # makes, and the largest video chunk (`MAX_CHUNK_PATCHES`).
    max_patches: int = LONGEST_BUCKET_LENGTH
    # Patch merger (`sd2_tpool`): each 2x2 window of patches becomes one token.
    merge_kernel_size: tuple[int, int] = MERGE_KERNEL_SIZE
    # Projector (`patchmergerv2`): merged token -> language-model width, then RMSNorm.
    text_hidden_size: int = 7168
    projector_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.qkv_hidden_size // self.num_attention_heads

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.patch_size * self.patch_size

    @property
    def padded_patch_dim(self) -> int:
        """`patch_dim` (588) rounded up to a whole tile (608), the width the patch rows and the patch
        embed weight have on device. The extra columns are explicit zeros on both sides, so the matmul
        does not depend on the values ttnn leaves in tile padding.

        This can potentially be removed in the future: today both tensors come from `ttnn.from_torch`,
        which zero-fills tile padding, so 588 works as long as that holds and nothing on device
        produces the patch rows. Drop it once that is guaranteed and tested.
        """
        return -(-self.patch_dim // TILE_SIZE) * TILE_SIZE

    @property
    def merge_area(self) -> int:
        return self.merge_kernel_size[0] * self.merge_kernel_size[1]

    @property
    def merged_dim(self) -> int:
        """Width of a merged token: the window's patches concatenated."""
        return self.hidden_size * self.merge_area

    @classmethod
    def from_hf_config(cls, config: dict | str | Path) -> HostConfig:
        """Read the `vision_config` block of a Kimi-K3 `config.json` (a dict, the file, or its folder).

        A missing key takes upstream's effective default, which is `KimiK3VisionConfig`'s and also
        this class's (the K3 values). Upstream's modeling code has other fallbacks (`bicubic`,
        biases on), but they never apply: the vision config always sets those attributes.
        The processor fields (`in_patch_limit`) are not in `config.json` and always keep their defaults.
        """
        if not isinstance(config, dict):
            path = Path(config)
            if path.is_dir():
                path = path / "config.json"
            config = json.loads(path.read_text())
        vc = config.get("vision_config", config)
        unsupported = {
            k: vc[k]
            for k, want in (
                ("norm_type", "rmsnorm"),
                ("mlp_type", "mlp2"),
                ("pos_emb_type", "divided_fixed"),
                ("activation_func", "gelu_pytorch_tanh"),
                ("merge_type", "sd2_tpool"),
                ("mm_projector_type", "patchmergerv2"),
                ("projector_hidden_act", "gelu"),
            )
            if k in vc and vc[k] != want
        }
        if unsupported:
            raise ValueError(f"vision_config differs from MoonViT-V2 in {unsupported}")
        d = cls()
        hidden_size = vc.get("vt_hidden_size", d.hidden_size)
        if vc.get("mm_hidden_size") not in (None, hidden_size):
            raise ValueError(f"mm_hidden_size {vc['mm_hidden_size']} != vt_hidden_size {hidden_size}")
        if "qkv_hidden_size" in vc and vc["qkv_hidden_size"] is None:
            raise ValueError("qkv_hidden_size null (attention width = vt_hidden_size) is not MoonViT-V2")
        return cls(
            hidden_size=hidden_size,
            intermediate_size=vc.get("vt_intermediate_size", d.intermediate_size),
            num_hidden_layers=vc.get("vt_num_hidden_layers", d.num_hidden_layers),
            num_attention_heads=vc.get("vt_num_attention_heads", d.num_attention_heads),
            qkv_hidden_size=vc.get("qkv_hidden_size", d.qkv_hidden_size),
            patch_size=vc.get("patch_size", d.patch_size),
            pos_emb_interpolation_mode=vc.get("pos_emb_interpolation_mode", d.pos_emb_interpolation_mode),
            attn_bias=vc.get("attn_bias", d.attn_bias),
            linear_bias=vc.get("linear_bias", d.linear_bias),
            patch_embed_proj_bias=vc.get("patch_embed_proj_bias", d.patch_embed_proj_bias),
            pos_emb_time=vc.get("init_pos_emb_time", d.pos_emb_time),
            merge_kernel_size=tuple(vc.get("merge_kernel_size", d.merge_kernel_size)),
            text_hidden_size=vc.get("text_hidden_size", d.text_hidden_size),
            projector_norm_eps=vc.get("projector_ln_eps", d.projector_norm_eps),
        )


def check_grid(grid_thws: torch.Tensor, config: HostConfig) -> tuple[int, int, int]:
    """Validate a `grid_thws` of one still image (t = 1) or one video chunk of t frames and return its
    (t, h, w), h and w in patches.

    One grid per call; no packing. A chunk has at most `pos_emb_time` frames, all the same size. The
    processor pads images and frames to a multiple of `merge_kernel_size * patch_size` (28 px), so h and w
    are multiples of the merge kernel.
    """
    if tuple(grid_thws.shape) != (1, 3):
        raise ValueError(f"one grid per call, got grid_thws {grid_thws.tolist()}")
    t, h, w = grid_thws[0].tolist()
    if not 1 <= t <= config.pos_emb_time:
        raise ValueError(f"t={t} frames: a grid has 1 to {config.pos_emb_time}")
    kh, kw = config.merge_kernel_size
    if h < kh or w < kw or h % kh or w % kw:
        raise ValueError(f"grid {h}x{w} is not a positive multiple of the {kh}x{kw} merge kernel")
    if h > config.max_side_patches or w > config.max_side_patches or t * h * w > config.max_patches:
        grid = f"{h}x{w}" if t == 1 else f"{t}x{h}x{w}"
        raise ValueError(f"grid {grid} exceeds {config.max_side_patches} per side or {config.max_patches} patches")
    return t, h, w
