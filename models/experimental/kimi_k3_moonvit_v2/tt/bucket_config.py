# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The buckets: the padded lengths the encoder runs at.

`BucketConfig` is one padded length, with the frame counts it serves and its op configs (`OpConfigs`); `BUCKETS` are
the model's. `select_bucket` picks the one a grid runs in. `check_buckets` checks a config's buckets against each
other, and `check_bucket_split` against the number of devices they are split over. The device side of a bucket is
`bucket.Bucket`.

This module imports no ttnn, so host prep and the CPU tests can use it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .model_config import MoonViTConfig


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
# Default `MoonViTConfig.merge_kernel_size`.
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


# The length of the longest bucket (`BUCKETS`): the largest image or video chunk, rounded up to a length that serves
# every frame count.
_ALL_FRAMES_MULTIPLE = bucket_length_multiple(ALL_FRAME_COUNTS)  # 6,144
LONGEST_BUCKET_LENGTH = (
    math.ceil(max(MAX_PROCESSOR_PATCHES, MAX_CHUNK_PATCHES) / _ALL_FRAMES_MULTIPLE) * _ALL_FRAMES_MULTIPLE
)  # 73,728
# One device without the split runs at most one ring chip's share of the longest bucket.
ONE_DEVICE_MAX_PATCHES = LONGEST_BUCKET_LENGTH // RING_SIZE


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


class OpConfigs(NamedTuple):
    """The op configs of one bucket: ring attention's Q and K chunk sizes, in rows (`vision_attention.py`), and the
    blocks of every `Linear`. The modules take them per call, so one set of weights serves every bucket.

    Both chunk sizes are multiples of 32. A chunk size that divides each chip's rows leaves no chunk partly empty."""

    q_chunk_size: int
    k_chunk_size: int
    patch_embed: Matmul2DBlocks
    wqkv: MatmulBlocks
    wo: MatmulBlocks
    mlp_fc0: MatmulBlocks
    mlp_fc1: MatmulBlocks
    projector_fc0: MatmulBlocks
    projector_fc1: MatmulBlocks


@dataclass(frozen=True)
class BucketConfig:
    """One padded length the encoder runs at: every grid in it is padded to `padded_length` rows, split over
    the ring. It serves grids of `frame_counts` frames. Its length must be a multiple of
    `bucket_length_multiple(frame_counts)` (`check_bucket_split` checks it for the mesh)."""

    padded_length: int
    op_configs: OpConfigs
    frame_counts: tuple[int, ...] = ALL_FRAME_COUNTS

    def holds(self, t: int, h: int, w: int) -> bool:
        return t in self.frame_counts and t * h * w <= self.padded_length


# In order of length.
BUCKETS = (
    BucketConfig(
        padded_length=1024,
        frame_counts=(1, 2),
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=2048,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=4096,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=6144,
        frame_counts=ALL_FRAME_COUNTS,
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=8192,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=10240,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=12288,
        frame_counts=ALL_FRAME_COUNTS,
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=16384,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=20480,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=24576,
        frame_counts=ALL_FRAME_COUNTS,
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=30720,
        frame_counts=ALL_FRAME_COUNTS,
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=36864,
        frame_counts=ALL_FRAME_COUNTS,
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=45056,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=55296,
        frame_counts=ALL_FRAME_COUNTS,
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=67584,
        frame_counts=ALL_FRAME_COUNTS,
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
    BucketConfig(
        padded_length=LONGEST_BUCKET_LENGTH,
        frame_counts=ALL_FRAME_COUNTS,
        op_configs=OpConfigs(
            q_chunk_size=192,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=12, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
        ),
    ),
)


def check_buckets(config: MoonViTConfig) -> None:
    """ValueError unless `config.buckets` have distinct lengths, each serves one or more distinct frame counts from 1
    to `pos_emb_time`, and every frame count has a bucket that holds its largest grid, `max_patches` patches."""
    lengths = [bucket.padded_length for bucket in config.buckets]
    if len(set(lengths)) != len(lengths):
        raise ValueError(f"two buckets of the same length: {lengths}")
    for bucket in config.buckets:
        counts = bucket.frame_counts
        if not counts or len(set(counts)) != len(counts) or not all(1 <= t <= config.pos_emb_time for t in counts):
            raise ValueError(
                f"frame_counts={counts} of the {bucket.padded_length}-row bucket: expected one or more distinct "
                f"counts from 1 to {config.pos_emb_time}"
            )
    for t in range(1, config.pos_emb_time + 1):
        longest = max((bucket.padded_length for bucket in config.buckets if t in bucket.frame_counts), default=0)
        if longest < config.max_patches:
            raise ValueError(
                f"no bucket holds {config.max_patches} patches of {t}-frame grids: the longest that serves them has "
                f"{longest} rows"
            )


def select_bucket(config: MoonViTConfig, t: int, h: int, w: int) -> BucketConfig:
    """The shortest of `config.buckets` that serves t frames and holds a (t, h, w) grid."""
    holding = [bucket for bucket in config.buckets if bucket.holds(t, h, w)]
    if not holding:
        raise ValueError(f"no bucket holds grid {t}x{h}x{w}")
    return min(holding, key=lambda bucket: bucket.padded_length)


def check_bucket_split(config: MoonViTConfig, sp_factor: int) -> None:
    """ValueError unless each bucket splits over `sp_factor` devices into whole tiles after merging, for every frame
    count it serves, and its attention chunks are whole tiles."""
    for bucket in config.buckets:
        multiple = bucket_length_multiple(bucket.frame_counts, sp_factor, config.merge_area)
        if bucket.padded_length <= 0 or bucket.padded_length % multiple:
            raise ValueError(
                f"a bucket of {bucket.padded_length} rows does not split into tiles over {sp_factor} devices "
                f"after merging grids of {bucket.frame_counts} frames: it must be a multiple of {multiple}"
            )
        for name in ("q_chunk_size", "k_chunk_size"):
            size = getattr(bucket.op_configs, name)
            if size <= 0 or size % TILE_SIZE:
                raise ValueError(
                    f"{name}={size} of the {bucket.padded_length}-row bucket is not a multiple of {TILE_SIZE}"
                )
