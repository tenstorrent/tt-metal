# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The buckets: the padded lengths the encoder runs at.

`BucketConfig` is one padded length, with the frame counts it serves and its op configs (`OpConfigs`); `BUCKETS` are
the model's. `select_bucket` picks the one a grid runs in. `check_buckets` checks a config's buckets against each
other, and `check_bucket_split` against the number of devices they are split over. The device side of a bucket is
`bucket.Bucket`.

The memory configs in `BUCKETS` are ttnn objects, so host prep must not import this module: what it needs of the
buckets is in `host_config.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import ttnn

from .host_config import ALL_FRAME_COUNTS, LONGEST_BUCKET_LENGTH, RING_SIZE, TILE_SIZE, bucket_length_multiple

if TYPE_CHECKING:
    from .model_config import MoonViTConfig


# One device without the split runs at most one ring chip's share of the longest bucket.
ONE_DEVICE_MAX_PATCHES = LONGEST_BUCKET_LENGTH // RING_SIZE


def block_sharded(
    grid_x: int,
    grid_y: int,
    shard_shape: list[int],
    orientation: ttnn.ShardOrientation = ttnn.ShardOrientation.ROW_MAJOR,
) -> ttnn.MemoryConfig:
    """L1 block sharded over the first `grid_x` columns and `grid_y` rows of cores, with shards of `shard_shape`
    [rows, columns].

    The shards in `BUCKETS` are what each core writes of a `minimal_matmul` output of that size, so that it writes to
    its own L1. The matmul splits the output's rows over the grid's rows and its columns over the grid's columns, or
    the other way round (`COL_MAJOR` here) when the output has more rows than columns."""
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(cores, shard_shape, orientation)
    )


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


class MemoryConfigs(NamedTuple):
    """Where every `Linear`'s output and the encoder blocks' other tensors are. What is in L1 while an op runs shares
    each core's L1 with the op's circular buffers, so what is there limits the block and chunk sizes."""

    # The patch embed's output, before the position embeddings are added.
    patch_embed: ttnn.MemoryConfig
    # The fp32 residual stream between blocks, from the patch embed to the final norm. Allocated while the ring
    # attention runs.
    residual: ttnn.MemoryConfig
    # The fp32 residual stream between a block's attention and its MLP.
    post_attention_residual: ttnn.MemoryConfig
    # wo's and fc1's fp32 outputs, which are added to the residual stream.
    residual_updates: ttnn.MemoryConfig
    # wqkv's outputs q, k and v, before the split into heads. Not sharded.
    qkv: ttnn.MemoryConfig
    # The attention output with its heads merged, wo's input. Not sharded.
    merged_heads: ttnn.MemoryConfig
    # The MLP's hidden activations: fc0's output, before and after the GELU.
    mlp_hidden: ttnn.MemoryConfig
    # The projector's hidden activations: its fc0's output, before and after the GELU.
    projector_hidden: ttnn.MemoryConfig
    # The projector's fc1's output, before the final norm.
    projector_output: ttnn.MemoryConfig


class OpConfigs(NamedTuple):
    """The op configs of one bucket: ring attention's Q and K chunk sizes, in rows (`vision_attention.py`), the
    blocks of every `Linear`, and the memory configs of the outputs. The modules take them per call, so one set of
    weights serves every bucket.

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
    memory_configs: MemoryConfigs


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
            q_chunk_size=32,
            k_chunk_size=256,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=1, k=8, n=4, subblock_h=1, subblock_w=4),
            wo=MatmulBlocks(m=1, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc0=MatmulBlocks(m=1, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc1=MatmulBlocks(m=1, k=4, n=4, subblock_h=1, subblock_w=4),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=block_sharded(grid_x=11, grid_y=8, shard_shape=[32, 96]),
                post_attention_residual=block_sharded(grid_x=11, grid_y=8, shard_shape=[32, 96]),
                residual_updates=block_sharded(grid_x=11, grid_y=8, shard_shape=[32, 96]),
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=block_sharded(grid_x=12, grid_y=8, shard_shape=[32, 352]),
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
        ),
    ),
    BucketConfig(
        padded_length=2048,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=64,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=2, k=8, n=4, subblock_h=1, subblock_w=4),
            wo=MatmulBlocks(m=2, k=8, n=3, subblock_h=1, subblock_w=3),
            mlp_fc0=MatmulBlocks(m=2, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc1=MatmulBlocks(m=2, k=4, n=3, subblock_h=1, subblock_w=3),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=block_sharded(grid_x=11, grid_y=8, shard_shape=[64, 96]),
                post_attention_residual=block_sharded(grid_x=11, grid_y=8, shard_shape=[64, 96]),
                residual_updates=block_sharded(grid_x=11, grid_y=8, shard_shape=[64, 96]),
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=block_sharded(grid_x=12, grid_y=8, shard_shape=[64, 352]),
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
        ),
    ),
    BucketConfig(
        padded_length=4096,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=128,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=2, k=8, n=4, subblock_h=2, subblock_w=2),
            wo=MatmulBlocks(m=4, k=8, n=3, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=2, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=3, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=block_sharded(grid_x=11, grid_y=8, shard_shape=[128, 96]),
                post_attention_residual=block_sharded(grid_x=11, grid_y=8, shard_shape=[128, 96]),
                residual_updates=block_sharded(grid_x=11, grid_y=8, shard_shape=[128, 96]),
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=ttnn.L1_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
            wqkv=MatmulBlocks(m=3, k=8, n=4, subblock_h=1, subblock_w=4),
            wo=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=3, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=2, subblock_w=2),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.L1_MEMORY_CONFIG,
                post_attention_residual=ttnn.L1_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=ttnn.L1_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
        ),
    ),
    BucketConfig(
        padded_length=8192,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=128,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=6, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc0=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=6, k=4, n=4, subblock_h=1, subblock_w=4),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=block_sharded(
                    grid_x=11, grid_y=8, shard_shape=[192, 128], orientation=ttnn.ShardOrientation.COL_MAJOR
                ),
                post_attention_residual=block_sharded(
                    grid_x=11, grid_y=8, shard_shape=[192, 128], orientation=ttnn.ShardOrientation.COL_MAJOR
                ),
                residual_updates=block_sharded(
                    grid_x=11, grid_y=8, shard_shape=[192, 128], orientation=ttnn.ShardOrientation.COL_MAJOR
                ),
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=ttnn.L1_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
        ),
    ),
    BucketConfig(
        padded_length=10240,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=96,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=2, k=8, n=4, subblock_h=1, subblock_w=4),
            wo=MatmulBlocks(m=7, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc0=MatmulBlocks(m=2, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc1=MatmulBlocks(m=7, k=4, n=4, subblock_h=1, subblock_w=4),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.L1_MEMORY_CONFIG,
                post_attention_residual=ttnn.L1_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=ttnn.L1_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
            wqkv=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.L1_MEMORY_CONFIG,
                residual_updates=block_sharded(
                    grid_x=12, grid_y=8, shard_shape=[256, 128], orientation=ttnn.ShardOrientation.COL_MAJOR
                ),
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=ttnn.L1_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
        ),
    ),
    BucketConfig(
        padded_length=16384,
        frame_counts=(1, 2, 4),
        op_configs=OpConfigs(
            q_chunk_size=160,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            wo=MatmulBlocks(m=6, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc0=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.L1_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=ttnn.L1_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
            wqkv=MatmulBlocks(m=7, k=8, n=4, subblock_h=1, subblock_w=4),
            wo=MatmulBlocks(m=7, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc0=MatmulBlocks(m=7, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc1=MatmulBlocks(m=5, k=4, n=4, subblock_h=1, subblock_w=4),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.DRAM_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=ttnn.L1_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
        ),
    ),
    BucketConfig(
        padded_length=24576,
        frame_counts=ALL_FRAME_COUNTS,
        op_configs=OpConfigs(
            q_chunk_size=96,
            k_chunk_size=512,
            patch_embed=Matmul2DBlocks(
                grid_x=12, grid_y=8, in0_block_w=19, subblock_h=1, subblock_w=3, out_block_h=11, out_block_w=3
            ),
            wqkv=MatmulBlocks(m=6, k=8, n=4, subblock_h=1, subblock_w=4),
            wo=MatmulBlocks(m=8, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc0=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            mlp_fc1=MatmulBlocks(m=4, k=4, n=4, subblock_h=4, subblock_w=1),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.DRAM_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.L1_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=ttnn.L1_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.L1_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.DRAM_MEMORY_CONFIG,
                merged_heads=ttnn.DRAM_MEMORY_CONFIG,
                mlp_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.DRAM_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.DRAM_MEMORY_CONFIG,
                merged_heads=ttnn.DRAM_MEMORY_CONFIG,
                mlp_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
            wqkv=MatmulBlocks(m=10, k=8, n=4, subblock_h=1, subblock_w=4),
            wo=MatmulBlocks(m=5, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc0=MatmulBlocks(m=10, k=8, n=4, subblock_h=1, subblock_w=4),
            mlp_fc1=MatmulBlocks(m=8, k=4, n=4, subblock_h=2, subblock_w=2),
            projector_fc0=MatmulBlocks(m=4, k=8, n=8, subblock_h=4, subblock_w=1),
            projector_fc1=MatmulBlocks(m=4, k=8, n=4, subblock_h=4, subblock_w=1),
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.DRAM_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.DRAM_MEMORY_CONFIG,
                merged_heads=ttnn.L1_MEMORY_CONFIG,
                mlp_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.DRAM_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.DRAM_MEMORY_CONFIG,
                merged_heads=ttnn.DRAM_MEMORY_CONFIG,
                mlp_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.DRAM_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.DRAM_MEMORY_CONFIG,
                merged_heads=ttnn.DRAM_MEMORY_CONFIG,
                mlp_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
            memory_configs=MemoryConfigs(
                patch_embed=ttnn.DRAM_MEMORY_CONFIG,
                residual=ttnn.DRAM_MEMORY_CONFIG,
                post_attention_residual=ttnn.DRAM_MEMORY_CONFIG,
                residual_updates=ttnn.L1_MEMORY_CONFIG,
                qkv=ttnn.DRAM_MEMORY_CONFIG,
                merged_heads=ttnn.DRAM_MEMORY_CONFIG,
                mlp_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_hidden=ttnn.DRAM_MEMORY_CONFIG,
                projector_output=ttnn.DRAM_MEMORY_CONFIG,
            ),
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
