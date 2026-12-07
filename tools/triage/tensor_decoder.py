# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Helpers for dump_tracked_tensors that turn the bytes of a tensor read from a device back into values.

A ROW_MAJOR page is one row. A TILE page is one tile, stored as its faces one after another, each row-major.
A transposed tile stores each face column by column, and its faces column by column too (see untranspose_tiles).
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from itertools import product
from math import prod
import sys

# DataType name -> array typecode. Block float, FP8 and microscaling formats are not decoded.
_ARRAY_TYPECODES: dict[str, str] = {
    "UINT8": "B",
    "INT8": "b",
    "UINT16": "H",
    "UINT32": "I",
    "INT32": "i",
    "FLOAT32": "f",
}
_BFLOAT16 = "BFLOAT16"
# Element size -> array typecode, to move whole elements around.
_ELEMENT_TYPECODES = {1: "B", 2: "H", 4: "I"}


def element_size(data_type: str) -> int | None:
    """Bytes per element, or None if the data type is not decoded."""
    if data_type == _BFLOAT16:
        return 2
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


def remove_padding(
    physical_bytes: bytes,
    element_size_bytes: int,
    physical_width: int,
    padded_shape: list[int],
    logical_shape: list[int],
) -> bytes:
    """
    Cut row-major data of the physical 2D shape down to logical_shape.

    Same walk as tt-metal's decode: a dimension a shape lacks counts as 1, and the logical matrices
    (last two dimensions) follow each other every padded_shape[-2] rows.
    physical_bytes may hold only the first whole rows; the result then holds the logical rows among them.
    """
    logical_height = logical_shape[-2] if len(logical_shape) >= 2 else 1
    logical_width = logical_shape[-1] if logical_shape else 1
    padded_height = padded_shape[-2] if len(padded_shape) >= 2 else 1
    row_bytes = physical_width * element_size_bytes
    kept_bytes = logical_width * element_size_bytes
    rows: list[bytes] = []
    for matrix in range(prod(logical_shape[:-2])):
        for row in range(logical_height):
            start = (matrix * padded_height + row) * row_bytes
            if start >= len(physical_bytes):
                return b"".join(rows)  # the data was the tensor's first rows only
            rows.append(physical_bytes[start : start + kept_bytes])
    return b"".join(rows)


def decode_values(data: bytes, data_type: str) -> array:
    """Decode little-endian bytes. Raises ValueError for data types element_size() does not know."""
    if data_type == _BFLOAT16:
        # A bfloat16 is the upper 16 bits of a float32.
        halves = array("H")
        halves.frombytes(data)
        if sys.byteorder != "little":
            halves.byteswap()
        return array("f", array("I", (half << 16 for half in halves)).tobytes())
    typecode = _ARRAY_TYPECODES.get(data_type)
    if typecode is None:
        raise ValueError(f"Values of data type {data_type} cannot be decoded")
    values = array(typecode)
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def encode_values(values: array) -> bytes:
    """Little-endian bytes of an array."""
    if sys.byteorder != "little":
        values = array(values.typecode, values)
        values.byteswap()
    return values.tobytes()
