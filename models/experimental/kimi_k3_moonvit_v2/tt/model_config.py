# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Configuration for the MoonViT-V2 encoder, patch merger and projector.

`MoonViTConfig` holds the architecture; its defaults are the Kimi-K3 `vision_config`, and
`from_hf_config` reads the same fields from a checkpoint's `config.json`. `VisionParallel` is the
mesh layout the TT modules receive, resolved from a sequence-parallel `ParallelFactor` and the
`TT_CCL` that owns the ring resources (`ccl.py`). This module imports no ttnn at import time, so host
prep and the CPU tests can use it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import torch

    import ttnn
    from .ccl import ParallelFactor, TT_CCL


# The processor's `in_patch_limit` (`preprocessor_config.json`).
IN_PATCH_LIMIT = 65536
# The largest grid the processor can produce for any image size: 510x132, from a 1889x7377 image.
# `in_patch_limit` is not a hard cap on it: the processor applies the limit to the image's whole
# patches before the resize, which rounds them down, and pads to 28 px after it.
MAX_PROCESSOR_PATCHES = 67320
# Video: the processor resizes each frame to `in_patch_limit_each_frame`
# and the encoder attends over chunks of `temporal_merge_kernel_size` frames at once, so one chunk is one
# sequence. The largest frame grid is 496x36, from a 489x7081 frame (found by searching every frame size
# up to 20,000 px a side; rounded down and padded as above), so the largest chunk, 71,424 patches, is
# larger than the largest image.
IN_PATCH_LIMIT_EACH_FRAME = 16384
TEMPORAL_MERGE_KERNEL_SIZE = 4
# The rest of the processor's video keys (`preprocessor_config.json`; `tt/video_prep.py`): a video's patch budget,
# the rate frames are sampled at, the frame cap (none) and how each chunk's start time is written.
IN_PATCH_LIMIT_VIDEO = 655360
SAMPLE_FPS = 8.0
MAX_NUM_FRAMES_EACH_VIDEO = None
MAX_FRAMES_PER_VIDEO = 640
MIN_CHUNK_TOKENS = 39
TIMESTAMP_MODE = "hh:mm:ss.fff"
MAX_FRAME_PATCHES = 17856
MAX_CHUNK_PATCHES = TEMPORAL_MERGE_KERNEL_SIZE * MAX_FRAME_PATCHES  # 71,424
# The layout the model targets: the padded sequence, RING_MAX_PATCHES rows, split over a ring of
# RING_SIZE chips. The padded length is the larger of MAX_PROCESSOR_PATCHES and MAX_CHUNK_PATCHES
# rounded up to RING_ROW_MULTIPLE, so every image the processor makes, and every video chunk, fits. One
# device without the split runs at most one ring chip's share of it, ONE_DEVICE_MAX_PATCHES rows.
RING_SIZE = 4
# Default `MoonViTConfig.merge_kernel_size`, defined here so the row multiple can use it.
MERGE_KERNEL_SIZE = (2, 2)
# Ring attention's Q and K chunk sizes, in rows (`vision_attention.py`).
Q_CHUNK_SIZE = 192
K_CHUNK_SIZE = 512
# Each chip's share of the padded length is a whole number of 32-row tiles after the merge of t frames
# of 2x2 windows, for every t of a chunk (what `resolve_parallel` checks for one frame, and
# `TT_Patch_Merger` for t), and of both attention chunks.
RING_ROW_MULTIPLE = RING_SIZE * math.lcm(
    *(MERGE_KERNEL_SIZE[0] * MERGE_KERNEL_SIZE[1] * 32 * t for t in range(1, TEMPORAL_MERGE_KERNEL_SIZE + 1)),
    Q_CHUNK_SIZE,
    K_CHUNK_SIZE,
)
RING_MAX_PATCHES = -(-max(MAX_PROCESSOR_PATCHES, MAX_CHUNK_PATCHES) // RING_ROW_MULTIPLE) * RING_ROW_MULTIPLE  # 73,728
ONE_DEVICE_MAX_PATCHES = RING_MAX_PATCHES // RING_SIZE


@dataclass(frozen=True)
class MoonViTConfig:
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
    # Device row count: every image is padded to `max_patches` rows, and ring attention masks the
    # padding. The default holds every grid the processor makes, and the largest video chunk
    # (`MAX_CHUNK_PATCHES`); a grid over it is rejected.
    max_patches: int = RING_MAX_PATCHES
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
        return -(-self.patch_dim // 32) * 32

    @property
    def merge_area(self) -> int:
        return self.merge_kernel_size[0] * self.merge_kernel_size[1]

    @property
    def merged_dim(self) -> int:
        """Width of a merged token: the window's patches concatenated."""
        return self.hidden_size * self.merge_area

    @classmethod
    def from_hf_config(cls, config: dict | str | Path) -> MoonViTConfig:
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


def check_grid(grid_thws: torch.Tensor, config: MoonViTConfig) -> tuple[int, int, int]:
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


class VisionParallel(NamedTuple):
    """Sequence parallelism only: weights are replicated, the sequence is split along `sp_axis`."""

    sp_axis: int | None
    sp_factor: int
    ccl: TT_CCL | None

    @property
    def sp(self) -> bool:
        return self.sp_factor > 1


def resolve_parallel(
    mesh_device: ttnn.MeshDevice,
    sequence_parallel: ParallelFactor | None,
    ccl: TT_CCL | None,
    config: MoonViTConfig,
) -> VisionParallel:
    sp = sequence_parallel
    if sp is None or sp.factor == 1:
        if config.max_patches > ONE_DEVICE_MAX_PATCHES:
            raise ValueError(
                f"max_patches={config.max_patches} on one device: it runs at most one ring chip's share, "
                f"{ONE_DEVICE_MAX_PATCHES} rows"
            )
        return VisionParallel(sp_axis=None, sp_factor=1, ccl=ccl)
    if ccl is None:
        raise ValueError("sequence parallelism needs a TT_CCL")
    if tuple(mesh_device.shape)[sp.mesh_axis] != sp.factor:
        raise ValueError(f"sp factor {sp.factor} != mesh axis {sp.mesh_axis} size {tuple(mesh_device.shape)}")
    if config.max_patches % (sp.factor * config.merge_area * 32):
        raise ValueError(
            f"max_patches={config.max_patches} does not split into tiles over {sp.factor} devices after merging"
        )
    return VisionParallel(sp_axis=sp.mesh_axis, sp_factor=sp.factor, ccl=ccl)


class MatmulBlocks(NamedTuple):
    """Block and subblock sizes, in tiles, of a `Linear`'s `ttnn.experimental.minimal_matmul`, or of its
    `ttnn.experimental.minimal_matmul_split` when the `Linear` splits its output (`output_chunks`)."""

    m: int
    k: int
    n: int
    subblock_h: int
    subblock_w: int


class Matmul2DBlocks(NamedTuple):
    """A `Linear`'s `ttnn.linear` with a 2D multicast program config
    (`MatmulMultiCoreReuseMultiCastProgramConfig`), sizes in tiles. Rows are split over the grid's
    `grid_y` rows and output columns over its `grid_x` columns; `Linear` derives the per-core
    block from the input's row count."""

    grid_x: int
    grid_y: int
    in0_block_w: int
    subblock_h: int
    subblock_w: int
    out_block_h: int
    out_block_w: int


# Picked by sweeping block sizes on one Blackhole chip (12x10 worker grid) at each layer's
# production shape at the time: one ring chip's share of a 67,584-row padded length, 16,896 rows (a
# quarter of that for the projector; `RING_MAX_PATCHES` is now 73,728, 18,432 rows a chip), with each
# layer's kernel config and with its input and output in DRAM or L1 as in the
# model (`vision_block.py`): wqkv and fc0 read their norm's output from L1, and wo and fc1 write theirs to
# L1. An L1 tensor and the matmul's circular buffers share each core's L1, which caps the block sizes
# those four can use. Subblocks hold at most 4 tiles: fp32 accumulation halves the destination
# register. Patch embed uses `ttnn.linear` with a 2D program config, which
# was faster than `minimal_matmul` in that sweep.
PATCH_EMBED_BLOCKS = Matmul2DBlocks(
    grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
)
# wqkv runs `minimal_matmul_split` (q, k and v as three outputs, all in DRAM), swept on its own in the same way.
WQKV_SPLIT_BLOCKS = MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1)
WO_BLOCKS = MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1)
MLP_FC0_BLOCKS = MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1)
MLP_FC1_BLOCKS = MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1)
PROJECTOR_FC0_BLOCKS = MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1)
PROJECTOR_FC1_BLOCKS = MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1)


def _kernel_config(mesh_device: ttnn.MeshDevice, fidelity: ttnn.MathFidelity, *, packer_l1_acc: bool = False):
    import ttnn

    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=packer_l1_acc,
    )


def compute_kernel_config(mesh_device: ttnn.MeshDevice):
    """HiFi4 with fp32 accumulation: the norms, patch embed and projector."""
    import ttnn

    return _kernel_config(mesh_device, ttnn.MathFidelity.HiFi4)


def linear_kernel_config(mesh_device: ttnn.MeshDevice):
    """HiFi3 with fp32 accumulation and packer L1 accumulation: the encoder's wqkv, wo, fc0 and fc1."""
    import ttnn

    return _kernel_config(mesh_device, ttnn.MathFidelity.HiFi3, packer_l1_acc=True)


def sdpa_kernel_config(mesh_device: ttnn.MeshDevice):
    """HiFi3 with fp32 accumulation: the ring attention op, which also uses its approximate exp
    (`vision_attention.py`)."""
    import ttnn

    return _kernel_config(mesh_device, ttnn.MathFidelity.HiFi3)
