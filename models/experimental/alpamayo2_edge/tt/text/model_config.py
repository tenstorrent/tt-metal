# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Layouts of the TTNN language model per mode.

Prefill runs the prompt in chunks of rows, each through every layer before the next, so one
chunk's activations stay in L1; decode runs one new token, padded to a tile row. Each mode keeps its
own copy of the matmul weights in DRAM: prefill's bfloat8_b, read interleaved; decode's and the lm_head's in
their ``Precision`` dtypes, width-sharded over the DRAM banks (``TtDecodeLinear``). The configs that depend on
the ``Precision`` are picked by the functions below.
"""

import math

import ttnn
from models.experimental.alpamayo2_edge.tt.matmul_config import DecodeMatmulConfig, Matmul1DConfig, MatmulConfig
from models.experimental.alpamayo2_edge.tt.model_config import (
    TILE,
    MatmulPrecision,
    largest_divisor,
    matmul_compute_config,
    sdpa_program_config,
    sharded_norm_program_config,
)

# Whatever the prefill reads or builds over the whole prompt: the frames' patches, the token ids and
# gather rows, the gathered input embeddings, the per-chunk rotary tables and the last-token selector.
# Only one chunk's activations fit in L1.
PREFILL_INPUT_MEMORY_CONFIG = ttnn.DRAM_MEMORY_CONFIG
# One chunk's activations.
PREFILL_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
DECODE_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
DECODE_ROWS = TILE
# KV cache rows: the prompt, its chain of thought and the expert's action rows at the end must fit. The expert
# attends over every row on each flow step, so the cache is the fewest whole pages above a driving prompt's
# ~3.3k tokens with room for a long chain of thought.
MAX_CACHE_LEN = 3584
# Prefill pads the prompt to a multiple of these rows. Causal attention keeps the padding rows out of
# every prompt row. Their cache rows lie past the prompt, and each decode step writes its own row before
# decode attention reads up to it, so no step reads a padding row.
PREFILL_ROW_ALIGN = 128
# Measured on a P100 over the driving prompt's chunks. A last chunk shorter than a query chunk runs as
# one partial block.
SDPA_PREFILL_Q_CHUNK = 256
SDPA_PREFILL_K_CHUNK = 256
# Rows per page when the chunked SDPA reads a layer's contiguous cache as a paged one
# (``TtLayerKVCache``): one KV head's run of rows, so the cache length must be a multiple of it.
KV_PAGE_ROWS = 256
# The decode attention's key chunk over a bf8 cache; the cache length must be a multiple of it.
SDPA_DECODE_BF8_K_CHUNK = 512


def prefill_chunk_rows(prefill: MatmulPrecision) -> int:
    """Rows of a prefill chunk, bounded by L1: the MLP's 9216-wide intermediate of a chunk is its largest live
    set. Chunk starts are multiples of it, and the chunked SDPA needs them to be multiples of its query and key
    chunk sizes."""
    if not prefill.fp32_accumulation:
        # The driving prompt in one chunk, the most measured to fit on a P100 at LoFi: a second chunk of a few
        # hundred rows costs nearly as much as a full one, its matmuls bound by reading the weights.
        return 3328
    return 2048


# Measured per matmul on a P100 with the input and output in L1 interleaved, on the device's whole grid
# (``prefill_grid``): its rows of cores take a chunk's tile rows, its columns the output columns.
PREFILL_QKV_MATMUL = MatmulConfig(in0_block_w=8, transpose_mcast=False)
PREFILL_O_PROJ_MATMUL = MatmulConfig(in0_block_w=8, transpose_mcast=False)
# The core rows of a P100's grid, over which the fc1 passes below were measured to fit in L1.
P100_CORE_ROWS = 10


def prefill_fc1_matmul(prefill: MatmulPrecision) -> MatmulConfig:
    """No 2D multicast fc1 fits a whole chunk's circular buffers in L1, so fc1 runs a chunk in passes of at most
    ``max_rows``, leaving room for the decoder's residual stream and normed input."""
    if not prefill.fp32_accumulation:
        # bf16 accumulation halves the accumulation buffer, so whole per-core blocks fit. With a bf8 output
        # (``prefill_output_dtype``), two passes of a 3328-row chunk fit; each pass reads the weights from DRAM
        # again, so fewer passes are faster. bf16 accumulation holds twice ``DEST_TILES`` destination tiles,
        # room for a 2x3 subblock. Measured at LoFi.
        return MatmulConfig(in0_block_w=4, out_subblock_w=3, out_subblock_h=2, transpose_mcast=False, max_rows=1664)
    # The fp32 accumulation buffer covers ``out_block_h`` of a core's tile rows at a time.
    return MatmulConfig(in0_block_w=4, transpose_mcast=False, max_rows=1280, out_block_h=2)


def prefill_fc2_matmul(prefill: MatmulPrecision) -> MatmulConfig:
    if not prefill.fp32_accumulation:
        # bf16 accumulation lets an output subblock take more tiles than ``DEST_TILES``.
        return MatmulConfig(in0_block_w=8, out_subblock_w=6, transpose_mcast=False)
    return MatmulConfig(in0_block_w=8, transpose_mcast=False)


def prefill_output_dtype(prefill: MatmulPrecision) -> ttnn.DataType:
    """fc1's and the attention output projection's output dtype: bf8 at bf16 accumulation, which halves their
    L1 and their readers' reads (the square and fc2; the residual add); bf16 otherwise."""
    return ttnn.bfloat16 if prefill.fp32_accumulation else ttnn.bfloat8_b


def prefill_grid(device) -> ttnn.CoreGrid:
    """The prefill matmuls' grid: every core of the device (11 x 10 on a P100)."""
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreGrid(x=grid.x, y=grid.y)


def check_fc1_pass_fits(fc1: MatmulConfig, grid: ttnn.CoreGrid):
    """The prefill matmul configs are measured on a P100; fail here, not inside an op, on a grid where
    fc1's passes hold more tile rows per core than were measured to fit in L1."""
    tile_rows = math.ceil(fc1.max_rows // TILE / grid.y)
    measured = math.ceil(fc1.max_rows // TILE / P100_CORE_ROWS)
    assert tile_rows <= measured, (
        f"fc1 passes of {fc1.max_rows} rows hold {tile_rows} tile rows per core over "
        f"{grid.y} core rows, more than the {measured} measured to fit in L1"
    )


# Decode's residual stream is width-sharded over this many cores of the grid's first row. One row keeps the
# shard grid a rectangle, which the sharded RMSNorm needs; the decode matmuls read and write the same layout.
DECODE_RESIDUAL_CORES = 8
# The MLP intermediate's cores: fc1 writes it there and its relu and square run on them, the fastest core count
# measured for that op. fc2 reads it there or, resharded, on the residual's cores (``decode_fc2_matmul``).
DECODE_MLP_CORES = 32
# Cores per DRAM bank and input blocks measured per matmul on a P100 for one decode token, within a microsecond of
# the fastest input core count for each.
DECODE_QKV_MATMUL = DecodeMatmulConfig(input_cores=DECODE_RESIDUAL_CORES, workers_per_bank=4, in0_block_w=2)
DECODE_O_PROJ_MATMUL = DecodeMatmulConfig(input_cores=DECODE_RESIDUAL_CORES, workers_per_bank=2, in0_block_w=2)
DECODE_FC1_MATMUL = DecodeMatmulConfig(
    input_cores=DECODE_RESIDUAL_CORES, workers_per_bank=4, in0_block_w=2, output_cores=DECODE_MLP_CORES
)


def decode_fc2_matmul(weights: ttnn.DataType) -> DecodeMatmulConfig:
    if weights == ttnn.bfloat4_b:
        # Measured fastest reading the intermediate from the residual's cores, at LoFi.
        return DecodeMatmulConfig(input_cores=DECODE_RESIDUAL_CORES, workers_per_bank=2, in0_block_w=4)
    return DecodeMatmulConfig(
        input_cores=DECODE_MLP_CORES, workers_per_bank=3, in0_block_w=2, output_cores=DECODE_RESIDUAL_CORES
    )


# The fewest column chunks of the vocabulary whose lm_head output fits a core's L1.
LM_HEAD_CHUNKS = 2


def lm_head_matmul(weights: ttnn.DataType) -> DecodeMatmulConfig:
    """Every vocabulary chunk's. The input core count is the one measured fastest on a P100, so the final
    norm's output is resharded to it."""
    if weights == ttnn.bfloat4_b:
        return DecodeMatmulConfig(input_cores=64, workers_per_bank=4, in0_block_w=4)
    return DecodeMatmulConfig(input_cores=64, workers_per_bank=3, in0_block_w=2)


def width_sharded_memory_config(device, width: int, cores: int) -> ttnn.MemoryConfig:
    """``[DECODE_ROWS, width]`` width-sharded in L1 over the first ``cores`` cores, row by row."""
    grid = ttnn.num_cores_to_corerangeset(cores, device.compute_with_storage_grid_size(), row_wise=True)
    return ttnn.create_sharded_memory_config(
        shape=(DECODE_ROWS, width // cores),
        core_grid=grid,
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def decode_residual_memory_config(device, hidden: int) -> ttnn.MemoryConfig:
    assert DECODE_RESIDUAL_CORES <= device.compute_with_storage_grid_size().x, "the residual's cores span one row"
    return width_sharded_memory_config(device, hidden, DECODE_RESIDUAL_CORES)


def decode_norm_program_config(hidden: int) -> ttnn.LayerNormShardedMultiCoreProgramConfig:
    """The RMSNorm over the decode residual's shards, writing the same shards."""
    return sharded_norm_program_config(
        (DECODE_RESIDUAL_CORES, 1), DECODE_ROWS // TILE, hidden // TILE // DECODE_RESIDUAL_CORES
    )


def decode_norm_kwargs(device, hidden: int) -> dict:
    """``TtTextRMSNorm``'s layout arguments for the decode residual: its shards in, the same shards out."""
    return {
        "memory_config": decode_residual_memory_config(device, hidden),
        "program_config": decode_norm_program_config(hidden),
    }


def prefill_rows(prompt_len: int) -> int:
    return math.ceil(prompt_len / PREFILL_ROW_ALIGN) * PREFILL_ROW_ALIGN


def prefill_chunk_spans(rows: int, chunk_rows: int) -> list[tuple[int, int]]:
    """``(first row, rows)`` of each ``chunk_rows``-row chunk of a ``rows``-row prefill; the last chunk is the
    remainder."""
    return [(start, min(chunk_rows, rows - start)) for start in range(0, rows, chunk_rows)]


def logit_row_selector_matmul(chunk_rows: int) -> Matmul1DConfig:
    """The selector picks one tile row out of the last chunk's ``chunk_rows``: one output tile column per core
    and the longest input block up to the one measured fastest on a P100."""
    return Matmul1DConfig(per_core_N=1, in0_block_w=largest_divisor(chunk_rows // TILE, 13))


def sdpa_prefill_program_config(device, exp_approx: bool):
    return sdpa_program_config(device, SDPA_PREFILL_Q_CHUNK, SDPA_PREFILL_K_CHUNK, exp_approx=exp_approx)


def decode_heads_memory_config(head_dim: int, core: tuple[int, int] = (0, 0)):
    """One token's heads ``[1, 1, padded heads, head_dim]``, height-sharded on one core, as the decode
    head, rotary and cache-update ops take them."""
    x, y = core
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))}),
            (TILE, head_dim),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


def decode_fc1_output_dtype(decode: MatmulPrecision) -> ttnn.DataType:
    """The decode MLP intermediate's dtype: bf8 at bf16 accumulation, which halves what each of fc2's DRAM-bank
    workers reads of it; bf16 otherwise."""
    return ttnn.bfloat16 if decode.fp32_accumulation else ttnn.bfloat8_b


def decode_linear_compute_config(device, decode: MatmulPrecision):
    """The decode matmuls accumulate in fp32 at either accumulation setting: bound by reading their weights, they
    measure faster with it on a P100 than without."""
    return matmul_compute_config(device, decode.fidelity, fp32_accumulation=True)


def sdpa_decode_program_config(device, cache_dtype: ttnn.DataType, exp_approx: bool):
    if cache_dtype == ttnn.bfloat8_b:
        # Measured fastest on a P100 over a bf8 cache.
        return sdpa_program_config(
            device, 0, SDPA_DECODE_BF8_K_CHUNK, exp_approx=exp_approx, max_cores_per_head_batch=4
        )
    # Zero chunk sizes let the op pick them for the cache length.
    return sdpa_program_config(device, 0, 0, exp_approx=exp_approx)
