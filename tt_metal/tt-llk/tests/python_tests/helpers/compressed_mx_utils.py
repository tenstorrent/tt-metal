# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host side of the Quasar compressed_custom_mm: the compressed weight stream and its metadata.

Both are described in tt_llk_quasar/llk_lib/experimental/llk_compressed_custom_mm_common.h, for the
version that compresses the weights per tile and for the one that compresses them per face. The
Blackhole counterpart, for BFP weights, is compressed_utils.py.

The last three functions are for the tests of the op: the Dest rows of an output tile, how the test
source splits an output that does not fit one Dest section, and in0 as a matrix from the L1 buffer
it lies in.
"""

import random

import numpy as np
import torch

from .format_config import QUASAR_DATA_FORMAT_ENUM_VALUES, DataFormat
from .golden_generators import FACE_DIM, TILE_DIM
from .pack import pack_mxint2, pack_mxint4, pack_mxint8
from .tile_constants import MAX_NUM_FACES_C_DIM, MAX_NUM_FACES_R_DIM, get_tile_params
from .tilize_untilize import tilize_block, untilize_block
from .unpack import unpack_mxint2, unpack_mxint4, unpack_mxint8

# Assignment entry of an all-zero weight tile: no data in the stream.
ZERO_TILE = None
# Assignment entry of an all-zero weight face. Its metadata word points at the face of zeros that
# all zero faces share.
ZERO_FACE = ZERO_TILE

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

# The formats a weight tile, or a weight face, can be stored in.
COMPRESSED_FORMATS = list(_PACKERS)

# Metadata word: format code in [27:20], offset of the tile or the face in the stream in [19:0], in
# 16 B units.
_ENTRY_FORMAT_SHIFT = 20
_ENTRY_ADDR_MASK = (1 << _ENTRY_FORMAT_SHIFT) - 1
_L1_ALIGNMENT = 16
# Metadata word of a zero tile.
_ZERO_TILE_ENTRY = 0

# The random weight mixes of the tests: the share of zero tiles or zero faces, and a fixed seed, so
# that a failing variant can be reproduced.
ZERO_FRACTION = 0.25
_ASSIGNMENT_SEED = 0

# The shared face of zeros is stored in the smallest format.
_ZERO_FACE_FORMAT = DataFormat.MxInt2

# A face takes its rows in Dest and never less than these, MAX_FPU_ROWS on the device.
MIN_FACE_DEST_ROWS = 8


# The three generators below fill a row-major rows x cols grid of units. The tile test passes the
# grid of weight tiles, kt_dim x ct_dim, and the face test the grid of weight faces, face_grid().


def assign_uniform(rows, cols, entry):
    """Every unit gets ``entry``, an MX DataFormat or ZERO_TILE."""
    return [entry] * (rows * cols)


def assign_random(rows, cols):
    """Each unit is a zero unit with probability ZERO_FRACTION, else in a random MX format."""
    rng = random.Random(_ASSIGNMENT_SEED)
    return [
        ZERO_TILE if rng.random() < ZERO_FRACTION else rng.choice(COMPRESSED_FORMATS)
        for _ in range(rows * cols)
    ]


def assign_with_zero_rows(rows, cols):
    """Like assign_random, but every odd row of the grid has zero units only."""
    assignment = assign_random(rows, cols)
    for row in range(1, rows, 2):
        assignment[row * cols : (row + 1) * cols] = [ZERO_TILE] * cols
    return assignment


def _metadata_entry(data_format, stream_offset):
    """Metadata word of a tile or a face stored in ``data_format``, ``stream_offset`` bytes into the stream."""
    assert (
        stream_offset % _L1_ALIGNMENT == 0
    ), "tiles and faces start on a 16 B boundary"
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


def face_grid(kt_dim, ct_dim):
    """Rows and columns of the grid of 16x16 faces of a kt_dim x ct_dim weight grid."""
    return MAX_NUM_FACES_R_DIM * kt_dim, MAX_NUM_FACES_C_DIM * ct_dim


def _pack_face(face, data_format):
    """Pack one row-major 16x16 face as a tile of one face; returns (L1 bytes, the face after MX quantization)."""
    packed = bytes(
        _PACKERS[data_format](face.reshape(-1), num_faces=1, face_r_dim=FACE_DIM)
    )
    dequant = _UNPACKERS[data_format](packed, num_faces=1, face_r_dim=FACE_DIM)
    return packed, dequant.reshape(FACE_DIM, FACE_DIM)


def _pack_units(in1, units, unit_dim, pack_unit, zero_entry, stream):
    """Append the stored units of in1, its tiles or its faces, to the stream and build the metadata.

    Args:
        in1: Row-major weights.
        units: (row, column, assignment entry) of every unit in the order of the metadata, the row
            and the column counted in units.
        unit_dim: Side of a unit in datums.
        pack_unit: _pack_tile or _pack_face.
        zero_entry: Metadata word of a zero unit.
        stream: What the stream holds in front of the stored units.

    Returns:
        (stream, metadata, in1_dequant), what the two packing functions below return.
    """
    entries = []
    in1_dequant = torch.zeros_like(in1, dtype=torch.bfloat16)

    for row, col, data_format in units:
        # ZERO_FACE is the same entry.
        if data_format is ZERO_TILE:
            entries.append(zero_entry)
            continue

        rows = slice(row * unit_dim, (row + 1) * unit_dim)
        cols = slice(col * unit_dim, (col + 1) * unit_dim)
        packed, dequant = pack_unit(in1[rows, cols], data_format)

        entries.append(_metadata_entry(data_format, len(stream)))
        stream += packed
        in1_dequant[rows, cols] = dequant

    metadata = np.array(entries, dtype=np.uint32).tobytes()
    return bytes(stream), metadata, in1_dequant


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

    tiles = [
        (k, c, assignment[k * ct_dim + c])
        for k, c in tiles_in_stream_order(kt_dim, ct_dim, ct_dim_per_block)
    ]
    return _pack_units(
        in1, tiles, TILE_DIM, _pack_tile, _ZERO_TILE_ENTRY, stream=bytearray()
    )


def pack_face_compressed_in1(in1, kt_dim, ct_dim, assignment, ct_dim_per_block=None):
    """Pack in1 into the weight stream and the metadata of the face version.

    Args:
        in1: Row-major weights [kt_dim * 32, ct_dim * 32].
        kt_dim, ct_dim: Weight grid in tiles.
        assignment: One entry per 16x16 face of the (2 * kt_dim) x (2 * ct_dim) face grid,
            row-major, an MX DataFormat or ZERO_FACE.
        ct_dim_per_block: Columns of weight tiles that one call of the op takes, see
            tiles_in_stream_order.

    Returns:
        (stream, metadata, in1_dequant): the L1 bytes of the stream and of the metadata, and in1
        after MX quantization, which is what the golden multiplies.
    """
    face_rows, face_cols = face_grid(kt_dim, ct_dim)
    assert (
        len(assignment) == face_rows * face_cols
    ), "one assignment entry per weight face"

    # The stream starts with the face of zeros, which the word of every zero face points at.
    stream = bytearray()
    zero_entry = _metadata_entry(_ZERO_FACE_FORMAT, len(stream))
    zero_face, _ = _pack_face(torch.zeros(FACE_DIM, FACE_DIM), _ZERO_FACE_FORMAT)
    stream += zero_face

    # Tile by tile, and the faces of a tile in the order the device unpacks them: top left, top
    # right, bottom left, bottom right.
    faces = [
        (face_row, face_col, assignment[face_row * face_cols + face_col])
        for k, c in tiles_in_stream_order(kt_dim, ct_dim, ct_dim_per_block)
        for face_row in range(MAX_NUM_FACES_R_DIM * k, MAX_NUM_FACES_R_DIM * (k + 1))
        for face_col in range(MAX_NUM_FACES_C_DIM * c, MAX_NUM_FACES_C_DIM * (c + 1))
    ]
    return _pack_units(in1, faces, FACE_DIM, _pack_face, zero_entry, stream)


def output_tile_dest_rows(in0_tile_rows):
    """Dest rows of one output tile, which has the rows of an in0 tile and the 32 columns of in1.

    16 rows up to [8, 32], 32 rows for [16, 32] and 64 rows for [32, 32].
    """
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(
        [in0_tile_rows, TILE_DIM]
    )
    return num_faces_r_dim * num_faces_c_dim * max(face_r_dim, MIN_FACE_DEST_ROWS)


def columns_per_block(ct_dim, rt_dim, section_tiles):
    """Columns of weight tiles that one call of the op takes in the test source.

    A call writes rt_dim rows of output tiles and has to fit one Dest section of section_tiles
    output tiles. The test source gives a call as many columns as fit, and a divisor of ct_dim, so
    that every call takes the same number. compressed_mm_ct_dim_per_block of the test source is the
    same rule, and the two have to agree: the stream and the metadata are packed in this order.
    """
    assert 1 <= rt_dim <= section_tiles, "one column of output tiles has to fit Dest"
    columns = min(ct_dim, section_tiles // rt_dim)
    while ct_dim % columns != 0:
        columns -= 1
    return columns


def in0_from_buffer(in0_buffer, start_tile, rt_dim):
    """in0 as the matrix the golden multiplies, [rt_dim * M, kt_dim * 32], from its L1 buffer.

    Args:
        in0_buffer: The buffer as one row of [M, 32] tiles, [M, tiles * 32], in the order the tiles
            have in L1: start_tile tiles that are not part of in0, and then the tile-rows of in0
            one after another.
        start_tile: Tiles in front of in0.
        rt_dim: Tile-rows of in0.
    """
    tile_rows = in0_buffer.shape[0]
    in0_tiles = in0_buffer[:, start_tile * TILE_DIM :]
    return (
        in0_tiles.reshape(tile_rows, rt_dim, -1)
        .permute(1, 0, 2)
        .reshape(rt_dim * tile_rows, -1)
    )
