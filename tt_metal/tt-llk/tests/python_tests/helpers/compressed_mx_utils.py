# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host side of the Quasar compressed_custom_mm: the compressed weight stream and its metadata.

Both are described in tt_llk_quasar/llk_lib/experimental/llk_compressed_custom_mm_common.h. The
Blackhole counterpart, for BFP weights, is compressed_utils.py.
"""

import random

import numpy as np
import torch

from .format_config import QUASAR_DATA_FORMAT_ENUM_VALUES, DataFormat
from .golden_generators import TILE_DIM
from .pack import pack_mxint2, pack_mxint4, pack_mxint8
from .tilize_untilize import tilize_block, untilize_block
from .unpack import unpack_mxint2, unpack_mxint4, unpack_mxint8

# Assignment entry of an all-zero weight tile: no data in the stream.
ZERO_TILE = None

_PACKERS = {
    DataFormat.MxInt8: pack_mxint8,
    DataFormat.MxInt4: pack_mxint4,
    DataFormat.MxInt2: pack_mxint2,
}
_UNPACKERS = {
    DataFormat.MxInt8: unpack_mxint8,
    DataFormat.MxInt4: unpack_mxint4,
    DataFormat.MxInt2: unpack_mxint2,
}

# The formats a weight tile can be stored in.
COMPRESSED_FORMATS = list(_PACKERS)

# Metadata word: format code in [27:20], offset of the tile in the stream in [19:0], in 16 B units.
_ENTRY_FORMAT_SHIFT = 20
_ENTRY_ADDR_MASK = (1 << _ENTRY_FORMAT_SHIFT) - 1
_L1_ALIGNMENT = 16
# Metadata word of a zero tile.
_ZERO_TILE_ENTRY = 0

# The random weight mixes of the tests: the share of zero tiles, and a fixed seed, so that a failing
# variant can be reproduced.
ZERO_FRACTION = 0.25
_ASSIGNMENT_SEED = 0


def assign_uniform(kt_dim, ct_dim, entry):
    """Every weight tile gets ``entry``, an MX DataFormat or ZERO_TILE."""
    return [entry] * (kt_dim * ct_dim)


def assign_random(kt_dim, ct_dim):
    """Each weight tile is a zero tile with probability ZERO_FRACTION, else a random MX format."""
    rng = random.Random(_ASSIGNMENT_SEED)
    return [
        ZERO_TILE if rng.random() < ZERO_FRACTION else rng.choice(COMPRESSED_FORMATS)
        for _ in range(kt_dim * ct_dim)
    ]


def assign_with_zero_rows(kt_dim, ct_dim):
    """Like assign_random, but every odd k-row has zero tiles only."""
    assignment = assign_random(kt_dim, ct_dim)
    for k in range(1, kt_dim, 2):
        assignment[k * ct_dim : (k + 1) * ct_dim] = [ZERO_TILE] * ct_dim
    return assignment


def _metadata_entry(data_format, stream_offset):
    """Metadata word of a tile stored in ``data_format``, ``stream_offset`` bytes into the stream."""
    assert stream_offset % _L1_ALIGNMENT == 0, "tiles start on a 16 B boundary"
    offset_16B = stream_offset // _L1_ALIGNMENT
    assert offset_16B <= _ENTRY_ADDR_MASK, "weight stream exceeds the 20-bit offset"
    # The device reads the format as its enum DataFormat.
    return offset_16B | (
        QUASAR_DATA_FORMAT_ENUM_VALUES[data_format] << _ENTRY_FORMAT_SHIFT
    )


def _pack_tile(tile, data_format):
    """Pack one row-major 32x32 tile; returns (L1 bytes, the tile after MX quantization)."""
    dimensions = [TILE_DIM, TILE_DIM]
    faces = tilize_block(tile, dimensions).flatten()
    packed = bytes(_PACKERS[data_format](faces))
    dequant = untilize_block(_UNPACKERS[data_format](packed), dimensions=dimensions)
    return packed, dequant


def tiles_in_stream_order(kt_dim, ct_dim, ct_dim_per_block=None):
    """(k, c) of every weight tile in the order of the stream and of the metadata.

    A call of the op takes the tiles of ct_dim_per_block columns in (k, c) order. A caller whose
    output does not fit one Dest section runs the op once per block of columns, so the blocks follow
    one another. Without ct_dim_per_block all columns are one block.
    """
    ct_dim_per_block = ct_dim_per_block or ct_dim
    assert ct_dim % ct_dim_per_block == 0, "every block has the same number of columns"
    return [
        (k, c)
        for block_start in range(0, ct_dim, ct_dim_per_block)
        for k in range(kt_dim)
        for c in range(block_start, block_start + ct_dim_per_block)
    ]


def pack_compressed_in1(in1, kt_dim, ct_dim, assignment, ct_dim_per_block=None):
    """Pack in1 into the compressed weight stream and its metadata.

    Args:
        in1: Row-major weights [kt_dim * 32, ct_dim * 32].
        kt_dim, ct_dim: Weight grid in tiles.
        assignment: One entry per tile in (k, c) order, an MX DataFormat or ZERO_TILE.
        ct_dim_per_block: Columns of weight tiles that one call of the op takes, see
            tiles_in_stream_order.

    Returns:
        (stream, metadata, in1_dequant): the L1 bytes of the stream and of the metadata, and in1
        after MX quantization, which is what the golden multiplies.
    """
    assert len(assignment) == kt_dim * ct_dim, "one assignment entry per weight tile"

    stream = bytearray()
    entries = []
    in1_dequant = torch.zeros_like(in1, dtype=torch.bfloat16)

    for k, c in tiles_in_stream_order(kt_dim, ct_dim, ct_dim_per_block):
        data_format = assignment[k * ct_dim + c]
        if data_format is ZERO_TILE:
            entries.append(_ZERO_TILE_ENTRY)
            continue

        rows = slice(k * TILE_DIM, (k + 1) * TILE_DIM)
        cols = slice(c * TILE_DIM, (c + 1) * TILE_DIM)
        packed, dequant = _pack_tile(in1[rows, cols], data_format)

        entries.append(_metadata_entry(data_format, len(stream)))
        stream += packed
        in1_dequant[rows, cols] = dequant

    metadata = np.array(entries, dtype=np.uint32).tobytes()
    return bytes(stream), metadata, in1_dequant
