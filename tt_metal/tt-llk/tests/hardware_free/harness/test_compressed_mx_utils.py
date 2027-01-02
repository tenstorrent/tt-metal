# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the host side of the Quasar compressed_custom_mm tests.

The device tests of the op skip themselves on ttsim, so nothing in the PR gate calls the packing
helpers of compressed_mx_utils.py. These checks need no device. They pack a small weight grid and
compare the metadata with words written out by hand from the layout in
tt_llk_quasar/llk_lib/experimental/llk_compressed_custom_mm_common.h: a change in the order of the
tiles, in the order of the faces of a tile, in the offsets or in the format codes fails here.

Metadata word: the format code in [27:20] (MxInt8 2, MxInt4 3, MxInt2 11) and the offset in the
stream in [19:0], in 16 B units.

The last checks are for what the tests derive from the shape of in0: the Dest rows of an output
tile, the columns of weight tiles one call of the op takes, and in0 as a matrix from its L1 buffer.
"""

import numpy as np
import pytest
import torch
from helpers.compressed_mx_utils import (
    ZERO_FACE,
    ZERO_TILE,
    columns_per_block,
    in0_from_buffer,
    output_tile_dest_rows,
    pack_compressed_in1,
    pack_face_compressed_in1,
)
from helpers.format_config import DataFormat
from helpers.golden_generators import FACE_DIM, TILE_DIM
from helpers.tile_constants import MAX_NUM_FACES_C_DIM, MAX_NUM_FACES_R_DIM
from helpers.tilize_untilize import tilize_block
from helpers.unpack import unpack_mxint2, unpack_mxint4, unpack_mxint8

I8, I4, I2 = DataFormat.MxInt8, DataFormat.MxInt4, DataFormat.MxInt2

# A 2 x 2 grid of weight tiles. One call of the op takes all columns, or one column when the output
# is split over two Dest sections: the stream and the metadata then hold column 0 and then column 1.
KT_DIM = 2
CT_DIM = 2
COLUMN_BLOCKS = {"one_block": None, "two_blocks": 1}
# (k, c) of the tiles in the order of the metadata.
TILE_ORDER = {
    "one_block": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "two_blocks": [(0, 0), (1, 0), (0, 1), (1, 1)],
}
# in0 for the check of in0_from_buffer: START_TILE tiles in front of it in its L1 buffer, and then
# RT_DIM tile-rows of KT_DIM tiles.
START_TILE = 2
RT_DIM = 3

L1_UNIT_BYTES = 16
OFFSET_BITS = 20

# The 4 x 4 grid of faces, row-major. The left two columns are the tiles of c = 0 and the upper two
# rows those of k = 0. Every tile has a mix of its own, and three of them have zero faces.
FACE_ROWS = [
    [I8, I4, ZERO_FACE, I2],
    [I2, ZERO_FACE, I4, I8],
    [ZERO_FACE, ZERO_FACE, I2, I2],
    [I4, I8, I8, ZERO_FACE],
]
FACE_ASSIGNMENT = [entry for row in FACE_ROWS for entry in row]

# A stored face takes 17 units of 16 B in MxInt8, 9 in MxInt4 and 5 in MxInt2: its 256 datums, and
# its 8 block scales padded to 16 B. The stream starts with the face of zeros that all zero faces
# share, in MxInt2, so the word of a zero face is 0x00B00000 and the first stored face is at offset 5.
# Four words per tile: top left, top right, bottom left, bottom right.
FACE_WORDS = {
    "one_block": [
        [0x00200005, 0x00300016, 0x00B0001F, 0x00B00000],  # tile (0, 0)
        [0x00B00000, 0x00B00024, 0x00300029, 0x00200032],  # tile (0, 1)
        [0x00B00000, 0x00B00000, 0x00300043, 0x0020004C],  # tile (1, 0)
        [0x00B0005D, 0x00B00062, 0x00200067, 0x00B00000],  # tile (1, 1)
    ],
    "two_blocks": [
        [0x00200005, 0x00300016, 0x00B0001F, 0x00B00000],  # tile (0, 0)
        [0x00B00000, 0x00B00000, 0x00300024, 0x0020002D],  # tile (1, 0)
        [0x00B00000, 0x00B0003E, 0x00300043, 0x0020004C],  # tile (0, 1)
        [0x00B0005D, 0x00B00062, 0x00200067, 0x00B00000],  # tile (1, 1)
    ],
}
# The face of zeros and the eleven stored faces.
FACE_STREAM_UNITS = 120

# Unpacker and size in 16 B units of a face, by the format code of its word.
FACE_BY_CODE = {2: (unpack_mxint8, 17), 3: (unpack_mxint4, 9), 11: (unpack_mxint2, 5)}

# One entry per tile in (k, c) order. A stored tile takes 66 units in MxInt8, 34 in MxInt4 and 18 in
# MxInt2: its 1024 datums and its 32 block scales. A zero tile takes none, and its word is 0. The
# two tiles in the middle differ in size, so the offsets differ with the order of the blocks.
TILE_ASSIGNMENT = [I8, I4, I2, ZERO_TILE]
TILE_WORDS = {
    "one_block": [0x00200000, 0x00300042, 0x00B00064, 0x00000000],
    "two_blocks": [0x00200000, 0x00B00042, 0x00300054, 0x00000000],
}
TILE_STREAM_UNITS = 118


def _in1():
    generator = torch.Generator().manual_seed(0)
    weights = torch.rand(KT_DIM * TILE_DIM, CT_DIM * TILE_DIM, generator=generator)
    return weights.to(torch.bfloat16)


def _words(metadata):
    return [hex(word) for word in np.frombuffer(metadata, dtype=np.uint32)]


@pytest.mark.parametrize("blocks", COLUMN_BLOCKS)
def test_face_metadata_words(blocks):
    stream, metadata, _ = pack_face_compressed_in1(
        _in1(), KT_DIM, CT_DIM, FACE_ASSIGNMENT, COLUMN_BLOCKS[blocks]
    )
    expected = [hex(word) for tile in FACE_WORDS[blocks] for word in tile]
    assert _words(metadata) == expected, "face metadata differs from the layout"
    assert (
        len(stream) == FACE_STREAM_UNITS * L1_UNIT_BYTES
    ), "the stream holds the face of zeros and the stored faces, nothing else"


@pytest.mark.parametrize("blocks", COLUMN_BLOCKS)
def test_face_metadata_word_points_at_its_face(blocks):
    stream, metadata, in1_dequant = pack_face_compressed_in1(
        _in1(), KT_DIM, CT_DIM, FACE_ASSIGNMENT, COLUMN_BLOCKS[blocks]
    )
    words = iter(np.frombuffer(metadata, dtype=np.uint32).tolist())

    for k, c in TILE_ORDER[blocks]:
        # The order in which the device unpacks the faces of a tile.
        for face_row, face_col in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            word = next(words)
            unpack, units = FACE_BY_CODE[word >> OFFSET_BITS]
            start = (word & ((1 << OFFSET_BITS) - 1)) * L1_UNIT_BYTES
            face = unpack(
                stream[start : start + units * L1_UNIT_BYTES],
                num_faces=1,
                face_r_dim=FACE_DIM,
            ).reshape(FACE_DIM, FACE_DIM)

            # Where the face is in the grid of faces, and what the golden multiplies for it.
            grid_row = MAX_NUM_FACES_R_DIM * k + face_row
            grid_col = MAX_NUM_FACES_C_DIM * c + face_col
            rows = slice(grid_row * FACE_DIM, (grid_row + 1) * FACE_DIM)
            cols = slice(grid_col * FACE_DIM, (grid_col + 1) * FACE_DIM)
            where = f"tile ({k}, {c}) face ({face_row}, {face_col})"
            assert torch.equal(
                face.to(in1_dequant.dtype), in1_dequant[rows, cols]
            ), f"{where}: the word does not point at the bytes of this face"

            is_zero = FACE_ROWS[grid_row][grid_col] is ZERO_FACE
            assert (
                bool((face == 0).all()) == is_zero
            ), f"{where}: only a zero face unpacks to zeros"


@pytest.mark.parametrize("blocks", COLUMN_BLOCKS)
def test_tile_metadata_words(blocks):
    stream, metadata, _ = pack_compressed_in1(
        _in1(), KT_DIM, CT_DIM, TILE_ASSIGNMENT, COLUMN_BLOCKS[blocks]
    )
    expected = [hex(word) for word in TILE_WORDS[blocks]]
    assert _words(metadata) == expected, "tile metadata differs from the layout"
    assert (
        len(stream) == TILE_STREAM_UNITS * L1_UNIT_BYTES
    ), "the stream holds the stored tiles, nothing else"


# In Dest a face takes its rows and never less than 8, and a tile has two faces up to [16, 32] and
# four as a [32, 32] tile.
@pytest.mark.parametrize(
    "in0_tile_rows, dest_rows",
    [(1, 16), (2, 16), (4, 16), (8, 16), (16, 32), (32, 64)],
)
def test_output_tile_dest_rows(in0_tile_rows, dest_rows):
    assert output_tile_dest_rows(in0_tile_rows) == dest_rows


# (ct_dim, rt_dim, output tiles of the Dest section) and the columns of one call: all of them when
# the output fits, the columns of one section when it is a whole number of sections, and otherwise
# the largest divisor of ct_dim that fits, which is 1 for a prime ct_dim.
@pytest.mark.parametrize(
    "ct_dim, rt_dim, section_tiles, columns",
    [
        (5, 1, 32, 5),
        (96, 1, 32, 32),
        (4, 2, 8, 4),
        (12, 2, 8, 4),
        (1, 8, 8, 1),
        (6, 2, 8, 3),
        (7, 1, 4, 1),
        (7, 2, 16, 7),
    ],
)
def test_columns_per_block(ct_dim, rt_dim, section_tiles, columns):
    assert columns_per_block(ct_dim, rt_dim, section_tiles) == columns


# The buffer for a tile of two short faces, of two full faces and of four faces.
@pytest.mark.parametrize("tile_rows", [8, 16, 32])
def test_in0_from_buffer_is_the_l1_tiles_in_rowmajor_order(tile_rows):
    buffer_tiles = START_TILE + RT_DIM * KT_DIM
    buffer_dimensions = [tile_rows, buffer_tiles * TILE_DIM]
    generator = torch.Generator().manual_seed(0)
    in0_buffer = torch.rand(buffer_dimensions, generator=generator).to(torch.bfloat16)

    in0 = in0_from_buffer(in0_buffer, START_TILE, RT_DIM)
    assert list(in0.shape) == [RT_DIM * tile_rows, KT_DIM * TILE_DIM]

    # Tile (r, k) of in0 is tile START_TILE + r * KT_DIM + k of the buffer.
    for r in range(RT_DIM):
        for k in range(KT_DIM):
            buffer_tile = START_TILE + r * KT_DIM + k
            assert torch.equal(
                in0[
                    r * tile_rows : (r + 1) * tile_rows,
                    k * TILE_DIM : (k + 1) * TILE_DIM,
                ],
                in0_buffer[:, buffer_tile * TILE_DIM : (buffer_tile + 1) * TILE_DIM],
            ), f"tile ({r}, {k}) of in0 is not tile {buffer_tile} of the buffer"

    # The tiles as they go to L1, and the tiles of in0 in row-major (r, k) order, both as the faces
    # of a tile one after another.
    tile_dimensions = [tile_rows, TILE_DIM]
    l1_tiles = tilize_block(
        in0_buffer, buffer_dimensions, tile_dimensions=tile_dimensions
    )
    in0_tiles = tilize_block(in0, list(in0.shape), tile_dimensions=tile_dimensions)
    assert torch.equal(
        l1_tiles[START_TILE:], in0_tiles
    ), "tile (r, k) of in0 is not L1 tile start_tile + r * kt_dim + k"
