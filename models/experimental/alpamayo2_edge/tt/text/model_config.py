# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Layouts of the TTNN language model per mode.

Prefill runs the prompt in chunks of rows, each through every layer before the next, so one
chunk's activations stay in L1; decode runs one new token, padded to a tile row. Matmul weights
are shared by both modes: bfloat8_b, tiled in DRAM, at the precision settings of
``tt/model_config.py``.
"""

import math

import ttnn
from models.experimental.alpamayo2_edge.tt.matmul_config import DecodeMatmulConfig, MatmulConfig
from models.experimental.alpamayo2_edge.tt.model_config import TILE

# Whatever the prefill reads or builds over the whole prompt: the frames' patches, the token ids and
# gather rows, the gathered input embeddings, the per-chunk rotary tables and the last-token selector.
# Only one chunk's activations fit in L1.
PREFILL_INPUT_MEMORY_CONFIG = ttnn.DRAM_MEMORY_CONFIG
# One chunk's activations.
PREFILL_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
DECODE_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
DECODE_ROWS = TILE
# KV cache rows: a driving prompt of about 3.3k tokens and its chain of thought.
MAX_CACHE_LEN = 4096
# Prefill pads the prompt to a multiple of these rows. Causal attention keeps the padding rows out of
# every prompt row. Their cache rows lie past the prompt, and each decode step writes its own row before
# decode attention reads up to it, so no step reads a padding row. A multiple of 128 rows splits into
# fc1's two equal passes of whole tiles (``PREFILL_FC1_MATMUL.passes``).
PREFILL_ROW_ALIGN = 128
# Measured on a P100 over the driving prompt's chunks. A last chunk shorter than a query chunk runs as
# one partial block.
SDPA_PREFILL_Q_CHUNK = 256
SDPA_PREFILL_K_CHUNK = 256
# Rows of a prefill chunk, bounded by L1: the MLP's 9216-wide intermediate of a chunk is its largest
# live set. Chunk starts are multiples of it, and the chunked SDPA needs them to be multiples of its
# query and key chunk sizes.
PREFILL_CHUNK_ROWS = 2048
# Rows per page when the chunked SDPA reads a layer's contiguous cache as a paged one
# (``TtLayerKVCache``): one KV head's run of rows, so the cache length must be a multiple of it.
KV_PAGE_ROWS = 256


# Measured per matmul on a P100 on 2048- and 1280-row chunks with the input and output in L1
# interleaved. They run on the device's whole grid
# (``prefill_grid``): its rows of cores take a chunk's tile rows, its columns the output columns. On
# a whole 2048-row chunk no 2D multicast fc1 fits its circular buffers in L1, so fc1 runs the chunk in
# passes of at most ``max_rows``, and its fp32 accumulation buffer covers ``out_block_h`` of a core's
# tile rows at a time, which leaves room for the decoder's residual stream and normed input in L1.
PREFILL_QKV_MATMUL = MatmulConfig(in0_block_w=8, transpose_mcast=False)
PREFILL_O_PROJ_MATMUL = MatmulConfig(in0_block_w=8, transpose_mcast=False)
PREFILL_FC1_MATMUL = MatmulConfig(in0_block_w=4, transpose_mcast=False, max_rows=1280, out_block_h=2)
PREFILL_FC2_MATMUL = MatmulConfig(in0_block_w=8, transpose_mcast=False)
# Tile rows per core of an fc1 pass on a P100 (1280 rows over 10 core rows), the most measured to fit.
PREFILL_FC1_TILE_ROWS_PER_CORE = 4


def prefill_grid(device) -> ttnn.CoreGrid:
    """The prefill matmuls' grid: every core of the device (11 x 10 on a P100)."""
    grid = device.compute_with_storage_grid_size()
    check_measured_configs(grid)
    return ttnn.CoreGrid(x=grid.x, y=grid.y)


def check_measured_configs(device_grid):
    """The prefill matmul configs are measured on a P100; fail here, not inside an op, on a grid where
    fc1's passes hold more tile rows per core than were measured to fit in L1."""
    tile_rows = math.ceil(PREFILL_FC1_MATMUL.max_rows // TILE / device_grid.y)
    assert tile_rows <= PREFILL_FC1_TILE_ROWS_PER_CORE, (
        f"fc1 passes of {PREFILL_FC1_MATMUL.max_rows} rows hold {tile_rows} tile rows per core over "
        f"{device_grid.y} core rows, more than the {PREFILL_FC1_TILE_ROWS_PER_CORE} measured to fit in L1"
    )


# Measured per matmul on a P100 for one decode token, with the activation and output on 32 cores so fc1's
# output is the layout fc2 reads.
DECODE_QKV_MATMUL = DecodeMatmulConfig(input_cores=32, workers_per_bank=4, in0_block_w=1)
DECODE_O_PROJ_MATMUL = DecodeMatmulConfig(input_cores=32, workers_per_bank=3, in0_block_w=2)
DECODE_FC1_MATMUL = DecodeMatmulConfig(input_cores=32, workers_per_bank=4, in0_block_w=1)
DECODE_FC2_MATMUL = DecodeMatmulConfig(input_cores=32, workers_per_bank=3, in0_block_w=2)
# The lm_head runs on the vocabulary in this many column chunks: a whole vocabulary's output does not fit a
# core's L1, and more chunks measured slower.
LM_HEAD_CHUNKS = 2
LM_HEAD_MATMUL = DecodeMatmulConfig(input_cores=64, workers_per_bank=3, in0_block_w=2)


def prefill_rows(prompt_len: int) -> int:
    return math.ceil(prompt_len / PREFILL_ROW_ALIGN) * PREFILL_ROW_ALIGN


def prefill_chunk_spans(rows: int) -> list[tuple[int, int]]:
    """``(first row, rows)`` of each chunk of a ``rows``-row prefill; the last chunk is the remainder."""
    return [(start, min(PREFILL_CHUNK_ROWS, rows - start)) for start in range(0, rows, PREFILL_CHUNK_ROWS)]


def sdpa_prefill_program_config(device):
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=SDPA_PREFILL_Q_CHUNK,
        k_chunk_size=SDPA_PREFILL_K_CHUNK,
        exp_approx_mode=False,
    )


def decode_heads_memory_config(head_dim: int):
    """One token's heads ``[1, 1, padded heads, head_dim]``, height-sharded on one core, as the decode
    head, rotary and cache-update ops take them."""
    return ttnn.create_sharded_memory_config(
        shape=(TILE, head_dim),
        core_grid=ttnn.CoreGrid(y=1, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def sdpa_decode_program_config(device):
    # Zero chunk sizes let the op pick them for the cache length.
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=0,
        k_chunk_size=0,
        exp_approx_mode=False,
    )
