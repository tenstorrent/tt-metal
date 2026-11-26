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
from models.experimental.alpamayo2_edge.tt.matmul_config import MatmulConfig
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
# decode attention reads up to it, so no step reads a padding row.
PREFILL_ROW_ALIGN = 128
# Measured on a P100 over the driving prompt's chunks: a chunk's few query blocks leave cores idle at
# smaller query chunks. A last chunk shorter than a query chunk runs as one partial block.
SDPA_PREFILL_Q_CHUNK = 256
SDPA_PREFILL_K_CHUNK = 256
# Rows of a prefill chunk, bounded by L1: the MLP's 9216-wide intermediate of a chunk is its largest
# live set. Chunk starts are multiples of it, and the chunked SDPA needs them to be multiples of its
# query and key chunk sizes.
PREFILL_CHUNK_ROWS = 2048
# Rows per page when the chunked SDPA reads a layer's contiguous cache as a paged one
# (``TtLayerKVCache``): one KV head's run of rows, so the cache length must be a multiple of it.
KV_PAGE_ROWS = 256


# Measured per matmul on a P100 on 2048- and 1280-row chunks (fc1 on 1024-row passes) with the input
# and output in L1 interleaved, where ttnn's own choice is up to 20x slower. The grid's 8 or 10 rows
# of cores take a chunk's tile rows, its 11 columns the output columns. On a whole 2048-row chunk no
# 2D multicast fc1 fits its circular buffers in L1, so fc1 runs the chunk in passes of at most
# ``max_rows``, and its fp32 accumulation buffer covers ``out_block_h`` of a core's tile rows at a
# time, which leaves room for the decoder's residual stream and normed input in L1.
PREFILL_QKV_MATMUL = MatmulConfig(in0_block_w=8, transpose_mcast=False, grid=(11, 10))
PREFILL_O_PROJ_MATMUL = MatmulConfig(in0_block_w=8, transpose_mcast=False, grid=(11, 10))
PREFILL_FC1_MATMUL = MatmulConfig(in0_block_w=4, transpose_mcast=False, grid=(11, 8), max_rows=1024, out_block_h=2)
PREFILL_FC2_MATMUL = MatmulConfig(in0_block_w=8, transpose_mcast=False, grid=(11, 10))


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
