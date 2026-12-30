# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""
Standardized tensor shape representation for LLK operations.

Replaces inconsistent tile size parameters (num_faces, face_r_dim,
narrow_tile, partial_face, VectorMode) with a unified class.
"""

from dataclasses import dataclass
from typing import Tuple

from .tile_constants import FACE_C_DIM, get_tile_params


@dataclass
class TileShape:
    """
    Standardized tensor shape representation for LLK operations.

    A tile is composed of faces arranged in a grid:
    - Total tile rows = face_r_dim * num_faces_r_dim
    - Total tile cols = face_c_dim * num_faces_c_dim

    Example: 32x32 tile = 4 faces of 16x16 (num_faces_r_dim=2, num_faces_c_dim=2)
    Example: 32x16 tile = 2 faces of 16x16 (num_faces_r_dim=2, num_faces_c_dim=1)
    """

    # Tile shape parameters
    face_r_dim: int  # Row dimension of each face (valid: 1/2/4/8/16; full face is 16)
    face_c_dim: int  # Column dimension of each face (always 16 for HW)
    num_faces_r_dim: int  # Number of faces in row dimension
    num_faces_c_dim: int  # Number of faces in column dimension

    def total_row_dim(self) -> int:
        """Get total tile row dimension"""
        return self.face_r_dim * self.num_faces_r_dim

    def total_col_dim(self) -> int:
        """Get total tile column dimension"""
        return self.face_c_dim * self.num_faces_c_dim

    def total_tile_size(self) -> int:
        """Get total number of datums in the tile"""
        return self.total_row_dim() * self.total_col_dim()

    def total_num_faces(self) -> int:
        """Get total number of faces"""
        return self.num_faces_r_dim * self.num_faces_c_dim

    @property
    def tile_dims(self) -> Tuple[int, int]:
        """Get total tile dimensions as (rows, cols)"""
        return (self.total_row_dim(), self.total_col_dim())

    @property
    def cpp_value(self) -> str:
        return f"ckernel::TensorShape{{{self.face_r_dim}, {self.face_c_dim}, {self.num_faces_r_dim}, {self.num_faces_c_dim}}}"

    @property
    def dst_tile_shape(self) -> str:
        return f"ckernel::trisc::DstTileShape::Tile32x{self.total_tile_size() // 32}"


def validate_tile_shape_tile_dependent_ops(tile_shape: TileShape) -> None:
    """
    Operations that are dependent on face positioning within a tile will have
    this function called to validate the tensor shape.

    Args:
        tile_shape: Tensor shape to validate

    Raises:
        AssertionError: If tensor shape is invalid
    """
    VALID_FACE_R_DIMS = [1, 2, 4, 8, 16]
    VALID_NUM_FACES = [1, 2, 4]

    assert (
        tile_shape.total_num_faces() in VALID_NUM_FACES
    ), f"total num_faces must be 1, 2, or 4, got {tile_shape.total_num_faces()}"
    assert (
        tile_shape.face_r_dim in VALID_FACE_R_DIMS
    ), f"face_r_dim must be 1, 2, 4, 8, or 16, got {tile_shape.face_r_dim}"
    assert (
        tile_shape.face_c_dim == FACE_C_DIM
    ), f"face_c_dim must be 16, got {tile_shape.face_c_dim}"


def construct_tile_shape(tile_dimensions: Tuple[int, int] = (32, 32)) -> TileShape:

    face_rows, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)

    return TileShape(
        face_r_dim=face_rows,
        face_c_dim=FACE_C_DIM,
        num_faces_r_dim=num_faces_r_dim,
        num_faces_c_dim=num_faces_c_dim,
    )


def cpp_tensor_shape(tile_shape: TileShape) -> str:
    """
    Emit a C++ ``ckernel::make_tensor_shape`` call that matches ``tile_shape``.

    Used by fuser code generators to construct the C++ TensorShape value
    expected by LLK functions taking a ``ckernel::TensorShape`` parameter.
    """
    return (
        "ckernel::make_tensor_shape("
        f"{tile_shape.face_r_dim}, "
        f"{tile_shape.face_c_dim}, "
        f"{tile_shape.num_faces_r_dim}, "
        f"{tile_shape.num_faces_c_dim})"
    )


def reduce_dense_output_tile_dims(
    tile_dims: Tuple[int, int], reduce_dim
) -> Tuple[int, int]:
    """Tile dims of the tiny output tile of a reduce written with dense tiles (Quasar DENSE_TILES).

    input                COL    ROW    SCALAR
    1x32 .. 16x32        1x32   16x16  16x16
    32x32                1x32   32x16  16x16
    16x16                16x16  16x16  16x16
    32x16                16x16  32x16  16x16
    """
    from .llk_params import ReduceDimension

    rows, cols = tile_dims
    if reduce_dim == ReduceDimension.Column:
        return (1, 32) if cols > 16 else (16, 16)
    if reduce_dim == ReduceDimension.Row:
        return (32, 16) if rows > 16 else (16, 16)
    return (16, 16)
