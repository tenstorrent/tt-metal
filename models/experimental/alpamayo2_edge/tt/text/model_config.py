# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Layouts of the TTNN language model per mode.

Prefill runs the whole prompt at once; decode runs one new token, padded to a tile row.
Matmul weights are shared by both modes: bfloat8_b, tiled in DRAM, at the precision settings of
``tt/model_config.py``.
"""

import math

import ttnn
from models.experimental.alpamayo2_edge.tt.model_config import TILE

PREFILL_MEMORY_CONFIG = ttnn.DRAM_MEMORY_CONFIG
DECODE_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
DECODE_ROWS = TILE
# KV cache rows: a driving prompt of about 3.3k tokens and its chain of thought.
MAX_CACHE_LEN = 4096
# Prefill pads the prompt to whole SDPA chunks. Causal attention keeps the padding rows out of every
# prompt row. Their cache rows lie past the prompt, and each decode step writes its own row before
# decode attention reads up to it, so no step reads a padding row.
SDPA_PREFILL_CHUNK = 128


def prefill_rows(prompt_len: int) -> int:
    return math.ceil(prompt_len / SDPA_PREFILL_CHUNK) * SDPA_PREFILL_CHUNK


def sdpa_prefill_program_config(device):
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=SDPA_PREFILL_CHUNK,
        k_chunk_size=SDPA_PREFILL_CHUNK,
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
