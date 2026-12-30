# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Helpers for dump_tensors that turn the bytes of a tensor read from a device back into values.

A ROW_MAJOR page is one row. A TILE page is one tile, stored as its faces one after another, each row-major. A block
float tile (BFLOAT8_B, BFLOAT4_B) stores the shared exponents of its values first, a byte per 16 values in that order,
then the values: a sign and a mantissa each, a byte (BFLOAT4_B: half a byte, the low half first).
"""

from array import array
from collections.abc import Iterable
from itertools import product
from math import prod

# DataType -> array typecode (BFLOAT16: its raw bits; block float: once unpack_block_float made it float32). FP8 and
# microscaling formats are not decoded.
_ARRAY_TYPECODES: dict[str, str] = {
    "BFLOAT16": "H",
    "BFLOAT8_B": "f",
    "BFLOAT4_B": "f",
    "UINT8": "B",
    "INT8": "b",
    "UINT16": "H",
    "UINT32": "I",
    "INT32": "i",
    "FLOAT32": "f",
}
# Element size -> array typecode, to move whole elements around.
_ELEMENT_TYPECODES = {1: "B", 2: "H", 4: "I"}
# Block float type -> bits of a value: a sign, the rest mantissa.
BLOCK_FLOAT_BITS = {"BFLOAT8_B": 8, "BFLOAT4_B": 4}
_SHARED_EXPONENT_VALUES = 16


def element_size(data_type: str) -> int | None:
    """Bytes per element, or None if the data type is not decoded."""
    typecode = _ARRAY_TYPECODES.get(data_type)
    return array(typecode).itemsize if typecode is not None else None


def shard_box(positions: Iterable[int], shard_shape: list[int]) -> list[int]:
    """
    The extent, in pages, of the positions a shard holds data at (row-major over shard_shape).

    A shard cut off at the tensor's edge holds data only in a box at its start.
    """
    box = [0] * len(shard_shape)
    for position in positions:
        for dim in reversed(range(len(shard_shape))):
            position, index = divmod(position, shard_shape[dim])
            box[dim] = max(box[dim], index + 1)
    return box


def box_positions(box: list[int], shard_shape: list[int]) -> list[int]:
    """Positions in the shard of the pages in a box at its start, row-major over the box."""
    strides = [prod(shard_shape[dim + 1 :]) for dim in range(len(shard_shape))]
    return [sum(i * s for i, s in zip(index, strides)) for index in product(*(range(extent) for extent in box))]


def untranspose_tiles(
    tile_bytes: bytes,
    element_size_bytes: int,
    tile_shape: tuple[int, int],
    face_shape: tuple[int, int],
    transpose_within_face: bool,
    transpose_of_faces: bool,
) -> bytes:
    """
    Put transposed tiles back in the order untilize() reads.

    Same rule as tt-metal's tilize (tilize_utils.cpp): a transposed face is stored column by column, and the faces
    are stored column by column only when the tile has more than one face in both directions.
    """
    tile_height, tile_width = tile_shape
    face_height, face_width = face_shape
    faces_high, faces_wide = tile_height // face_height, tile_width // face_width
    swap_faces = transpose_of_faces and faces_high > 1 and faces_wide > 1
    # order[k] is the stored position of element k of a normal tile.
    order: list[int] = []
    for face_row in range(faces_high):
        for face_column in range(faces_wide):
            face = face_column * faces_high + face_row if swap_faces else face_row * faces_wide + face_column
            for i in range(face_height):
                for j in range(face_width):
                    in_face = j * face_height + i if transpose_within_face else i * face_width + j
                    order.append(face * face_height * face_width + in_face)

    elements = array(_ELEMENT_TYPECODES[element_size_bytes], tile_bytes)
    tile_elements = tile_height * tile_width
    if len(elements) % tile_elements != 0:
        raise ValueError(f"{len(elements)} elements are not whole tiles of {tile_height} x {tile_width}")
    return array(
        elements.typecode,
        (elements[start + k] for start in range(0, len(elements), tile_elements) for k in order),
    ).tobytes()


def untilize(
    tile_bytes: bytes,
    element_size_bytes: int,
    tiles_per_row: int,
    tile_shape: tuple[int, int],
    face_shape: tuple[int, int],
) -> bytes:
    """Convert tiles, tiles_per_row to a row, to row-major bytes."""
    tile_height, tile_width = tile_shape
    face_height, face_width = face_shape
    faces_per_tile_row = tile_width // face_width
    face_row_bytes = face_width * element_size_bytes
    face_bytes = face_height * face_row_bytes
    tile_size = tile_height * tile_width * element_size_bytes
    num_tiles = len(tile_bytes) // tile_size
    if tiles_per_row <= 0 or num_tiles % tiles_per_row != 0:
        raise ValueError(f"{num_tiles} tile(s) do not form rows of {tiles_per_row}")

    rows: list[bytes] = []
    for tile_row in range(num_tiles // tiles_per_row):
        for row_in_tile in range(tile_height):
            face_row, row_in_face = divmod(row_in_tile, face_height)
            for tile_column in range(tiles_per_row):
                tile_start = (tile_row * tiles_per_row + tile_column) * tile_size
                for face_column in range(faces_per_tile_row):
                    face_start = tile_start + (face_row * faces_per_tile_row + face_column) * face_bytes
                    start = face_start + row_in_face * face_row_bytes
                    rows.append(tile_bytes[start : start + face_row_bytes])
    return b"".join(rows)


def decode_values(data: bytes, data_type: str) -> array:
    """Decode the bytes of a data type element_size() knows."""
    values = array(_ARRAY_TYPECODES[data_type], data)
    if data_type == "BFLOAT16":
        # A bfloat16 is the upper 16 bits of a float32.
        return array("f", array("I", (half << 16 for half in values)).tobytes())
    return values


def _block_float_bits(code: int, exponent: int, bits: int) -> int:
    """The float32 bits of a block float value, as tt-metal unpacks it (bfloat8.cpp, bfloat4.cpp)."""
    mantissa_bits = bits - 1
    sign, mantissa = code >> mantissa_bits, code & ((1 << mantissa_bits) - 1)
    if mantissa == 0:
        return sign << 31
    shift = mantissa_bits - mantissa.bit_length()  # until its top bit is set, which a float32 leaves out
    if shift > exponent:
        return 0  # flushed to zero
    mantissa = (mantissa << (shift + 1)) & ((1 << mantissa_bits) - 1)
    return sign << 31 | (exponent - shift) << 23 | mantissa << (23 - mantissa_bits)


def unpack_block_float(data: bytes, data_type: str, page_size: int, tile_values: int) -> bytes:
    """Whole tiles of a block float type as float32, in the order the tiles store their values."""
    bits = BLOCK_FLOAT_BITS[data_type]
    exponent_bytes = page_size - tile_values * bits // 8
    tables: dict[int, list[int]] = {}  # exponent -> the bits of each value code
    unpacked = array("I")
    for start in range(0, len(data), page_size):
        exponents, codes = data[start : start + exponent_bytes], data[start + exponent_bytes : start + page_size]
        for k in range(tile_values):
            exponent = exponents[k // _SHARED_EXPONENT_VALUES]
            if exponent not in tables:
                tables[exponent] = [_block_float_bits(code, exponent, bits) for code in range(1 << bits)]
            code = codes[k] if bits == 8 else codes[k // 2] >> 4 * (k % 2) & 0xF
            unpacked.append(tables[exponent][code])
    return unpacked.tobytes()


def block_float_offsets(k: int, data_type: str, page_size: int, tile_values: int) -> tuple[int, int | None, int]:
    """Where value k of a block float tile is, from the tile's start: its byte, which half of it (0 low, 1 high; None if
    all of it), and its shared exponent's byte."""
    bits = BLOCK_FLOAT_BITS[data_type]
    exponent_bytes = page_size - tile_values * bits // 8
    exponent = k // _SHARED_EXPONENT_VALUES
    if bits == 8:
        return exponent_bytes + k, None, exponent
    return exponent_bytes + k // 2, k % 2, exponent
