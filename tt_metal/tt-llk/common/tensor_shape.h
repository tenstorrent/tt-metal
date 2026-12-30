// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_assert.h"

namespace ckernel
{

/*
   The current max constraints are set for large default size of 32x32, but that is until tensorShape is piped to all ops
   Once it is piped to all ops, we can relax max number of faces, to be closer to description of a tensorshape
*/
constexpr std::uint8_t MAX_FACE_R_DIM      = 16;
constexpr std::uint8_t MAX_FACE_C_DIM      = 16;
constexpr std::uint8_t MAX_TILE_R_DIM      = 32;
constexpr std::uint8_t MAX_TILE_C_DIM      = 32;
constexpr std::uint8_t MAX_NUM_FACES_R_DIM = 2;
constexpr std::uint8_t MAX_NUM_FACES_C_DIM = 2;
constexpr std::uint8_t MAX_NUM_FACES       = MAX_NUM_FACES_R_DIM * MAX_NUM_FACES_C_DIM;

constexpr std::uint8_t MAX_FPU_ROWS           = 8;
constexpr std::uint8_t MAX_FPU_ROWS_LOG2      = 3;
constexpr std::uint8_t MAX_TILES_IN_HALF_DEST = 8;

/**
 * @brief Standardized tensor shape representation for LLK operations.
 *
 * Replaces inconsistent tile size parameters (num_faces, face_r_dim,
 * narrow_tile, partial_face, VectorMode) with a unified struct.
 *
 * A tile is composed of faces arranged in a grid:
 * - Total tile rows = face_r_dim * num_faces_r_dim
 * - Total tile cols = face_c_dim * num_faces_c_dim
 *
 * Example: 32x32 tile = 4 faces of 16x16 (num_faces_r_dim=2, num_faces_c_dim=2)
 * Example: 32x16 tile = 2 faces of 16x16 (num_faces_r_dim=2, num_faces_c_dim=1)
 */
struct __attribute__((packed)) TensorShape
{
    std::uint8_t face_r_dim;      ///< Row dimension of each face (valid: 1/2/4/8/16; full face is 16)
    std::uint8_t face_c_dim;      ///< Column dimension of each face (always 16 for HW)
    std::uint8_t num_faces_r_dim; ///< Number of faces in row dimension
    std::uint8_t num_faces_c_dim; ///< Number of faces in column dimension

    /// @brief Get total tile row dimension
    constexpr std::uint16_t total_row_dim() const
    {
        return static_cast<std::uint16_t>(face_r_dim) * num_faces_r_dim;
    }

    /// @brief Get total tile column dimension
    constexpr std::uint16_t total_col_dim() const
    {
        return static_cast<std::uint16_t>(face_c_dim) * num_faces_c_dim;
    }

    /// @brief Get total number of datums in the tile
    constexpr std::uint16_t total_tensor_size() const
    {
        return total_row_dim() * total_col_dim();
    }

    /// @brief Get total number of faces
    constexpr std::uint8_t total_num_faces() const
    {
        return num_faces_r_dim * num_faces_c_dim;
    }
};

static_assert(sizeof(TensorShape) == 4, "TensorShape must be 4 bytes");

constexpr bool operator==(const TensorShape& lhs, const TensorShape& rhs)
{
    return (lhs.face_r_dim == rhs.face_r_dim) && (lhs.face_c_dim == rhs.face_c_dim) && (lhs.num_faces_r_dim == rhs.num_faces_r_dim) &&
           (lhs.num_faces_c_dim == rhs.num_faces_c_dim);
}

constexpr bool operator!=(const TensorShape& lhs, const TensorShape& rhs)
{
    return !(lhs == rhs);
}

/**
 * @brief Get the register-file stride between tiny faces, in hardware tile indices.
 *
 * Faces shorter than MAX_FPU_ROWS occupy sparse MAX_FPU_ROWS-row slots.
 * @param tensor_shape: Shape with a valid face row dimension (1, 2, 4, 8, or 16).
 * @return Hardware tile index increment for one face; 1 for dense faces.
 * @note Use only when one hardware tile represents one face, rather than a full four-face tile.
 */
constexpr std::uint32_t tiny_face_stride(const TensorShape& tensor_shape)
{
    return (tensor_shape.face_r_dim < MAX_FPU_ROWS) ? (MAX_FPU_ROWS / tensor_shape.face_r_dim) : 1;
}

/**
 * @brief Get the register-file rows one face occupies, including tiny-face padding.
 *
 * @param tensor_shape: Shape with a valid face row dimension (1, 2, 4, 8, or 16).
 * @return MAX_FPU_ROWS for faces shorter than MAX_FPU_ROWS, face_r_dim otherwise.
 */
constexpr std::uint32_t padded_face_rows(const TensorShape& tensor_shape)
{
    return tensor_shape.face_r_dim * tiny_face_stride(tensor_shape);
}

/**
 * @brief Get the register-file rows one tile occupies, including tiny-face padding.
 *
 * @param tensor_shape: Shape with a valid face row dimension (1, 2, 4, 8, or 16).
 * @return total_num_faces() * @ref padded_face_rows.
 */
constexpr std::uint32_t padded_tile_rows(const TensorShape& tensor_shape)
{
    return tensor_shape.total_num_faces() * padded_face_rows(tensor_shape);
}

constexpr TensorShape DEFAULT_TENSOR_SHAPE = {MAX_FACE_R_DIM, MAX_FACE_C_DIM, MAX_NUM_FACES_R_DIM, MAX_NUM_FACES_C_DIM};
static_assert(DEFAULT_TENSOR_SHAPE == TensorShape {16, 16, 2, 2}, "TensorShape operator== must compare all fields");
static_assert(DEFAULT_TENSOR_SHAPE != TensorShape {16, 16, 2, 1}, "TensorShape operator!= must compare all fields");

/// Build a TensorShape from explicit face dimensions and face-grid counts.
constexpr TensorShape make_tensor_shape(
    const std::uint8_t face_r_dim, const std::uint8_t face_c_dim, const std::uint8_t num_faces_r_dim, const std::uint8_t num_faces_c_dim)
{
    return TensorShape {face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim};
}

/**
 * @brief Build a TensorShape from a face row dimension and flat face count.
 *
 * Bridges legacy APIs that still carry a flat face_r_dim / num_faces (e.g. CB metadata) into a
 * TensorShape. Argument order matches @ref make_tensor_shape_from_legacy: (face_r_dim, num_faces).
 * Uses a canonical face-grid decomposition for tile-dependent ops, constrained to
 * num_faces in {1, 2, 4}:
 *   - 1 -> 1x1 (e.g. 16x16 with face_r_dim=16)
 *   - 2 -> 1x2 (e.g. 16x32 with face_r_dim=16)
 *   - 4 -> 2x2 (e.g. 32x32 with face_r_dim=16)
 * The face column dimension is always 16 in hardware.
 *
 * Ambiguity: a flat num_faces == 2 cannot distinguish wide 16x32 (1x2) from narrow 32x16 (2x1).
 * This helper always chooses 1x2. It cannot express 32x16 / FR16_NF2x1. Callers that need a
 * narrow tile must use @ref make_tensor_shape with an explicit face grid instead. Metal-side
 * paths that already know real row/col dims (e.g. get_operand_tensor_shape) should not go
 * through this helper.
 *
 * @param face_r_dim: Row dimension of each face (defaults to the full 16-row face).
 * @param num_faces: Total number of faces in the tile (1, 2, or 4).
 */
constexpr TensorShape tensor_shape_from_num_faces(const std::uint32_t face_r_dim = MAX_FACE_R_DIM, const std::uint32_t num_faces = MAX_NUM_FACES)
{
    // num_faces == 2 always maps to 1x2 (wide), never 2x1 (narrow). See note above.
    const std::uint8_t num_faces_r_dim = (num_faces == 4) ? 2 : 1;
    const std::uint8_t num_faces_c_dim = (num_faces == 4) ? 2 : static_cast<std::uint8_t>(num_faces);
    return TensorShape {static_cast<std::uint8_t>(face_r_dim), MAX_FACE_C_DIM, num_faces_r_dim, num_faces_c_dim};
}

constexpr bool is_valid_face_r_dim(const std::uint8_t face_r_dim)
{
    return (face_r_dim == 1) || (face_r_dim == 2) || (face_r_dim == 4) || (face_r_dim == 8) || (face_r_dim == MAX_FACE_R_DIM);
}

// Out of line because C++17 allows no asm (the assert) in a constexpr body.
inline void assert_inexact_tile_dims_()
{
    LLK_ASSERT(false, "tile dims have no exact TensorShape");
}

/**
 * @brief Build a TensorShape from total tile dimensions.
 *
 * Up to 16 rows is one face row with face_r_dim = tile_r_dim, 32 rows is two 16-row face rows; 16 columns is
 * one face column, 32 columns is two. Examples: 8x32 -> {8, 16, 1, 2}, 32x16 -> {16, 16, 2, 1}.
 *
 * @param tile_r_dim: Tile rows (1, 2, 4, 8, 16, or 32).
 * @param tile_c_dim: Tile columns (16 or 32).
 * @note Asserts the dims map to a TensorShape exactly (when LLK asserts are on).
 */
constexpr TensorShape tensor_shape_from_tile_dims(const std::uint32_t tile_r_dim, const std::uint32_t tile_c_dim)
{
    const std::uint8_t face_r_dim      = static_cast<std::uint8_t>(tile_r_dim > MAX_FACE_R_DIM ? MAX_FACE_R_DIM : tile_r_dim);
    const std::uint8_t num_faces_r_dim = tile_r_dim > MAX_FACE_R_DIM ? MAX_NUM_FACES_R_DIM : 1;
    const std::uint8_t num_faces_c_dim = tile_c_dim > MAX_FACE_C_DIM ? MAX_NUM_FACES_C_DIM : 1;
    if (!(((face_r_dim * num_faces_r_dim) == tile_r_dim) && ((MAX_FACE_C_DIM * num_faces_c_dim) == tile_c_dim) && is_valid_face_r_dim(face_r_dim)))
    {
        assert_inexact_tile_dims_();
    }
    return TensorShape {face_r_dim, MAX_FACE_C_DIM, num_faces_r_dim, num_faces_c_dim};
}

/**
 * @brief Returns whether Input 0 (SrcB) and Input 1 (SrcA) form a supported matmul TensorShape pair.
 *
 * @param src_b_shape: Input 0/SrcB tile shape.
 * @param src_a_shape: Input 1/SrcA tile shape.
 */
constexpr bool validate_matmul_tensor_shapes_(const TensorShape src_b_shape, const TensorShape src_a_shape)
{
    if ((src_b_shape.face_c_dim != MAX_FACE_C_DIM) || (src_a_shape.face_c_dim != MAX_FACE_C_DIM) || (src_a_shape.face_r_dim != MAX_FACE_R_DIM) ||
        !is_valid_face_r_dim(src_b_shape.face_r_dim))
    {
        return false;
    }
    if ((src_b_shape.face_r_dim != MAX_FACE_R_DIM) && ((src_b_shape.num_faces_r_dim != 1) || (src_b_shape.num_faces_c_dim != 2)))
    {
        return false;
    }

    constexpr std::uint8_t supported_pairs[][4] = {
        {1, 2, 2, 1}, // (1x32, 2x32, 4x32, 8x32, 16x32) * 32x16
        {1, 2, 2, 2}, // (1x32, 2x32, 4x32, 8x32, 16x32) * 32x32
        {2, 2, 2, 1}, // 32x32 * 32x16
        {2, 2, 2, 2}, // 32x32 * 32x32
        {1, 1, 1, 1}, // 16x16 * 16x16
        {2, 1, 1, 2}, // 32x16 * 16x32
    };
    for (const auto& pair : supported_pairs)
    {
        if ((src_b_shape.num_faces_r_dim == pair[0]) && (src_b_shape.num_faces_c_dim == pair[1]) && (src_a_shape.num_faces_r_dim == pair[2]) &&
            (src_a_shape.num_faces_c_dim == pair[3]))
        {
            return true;
        }
    }
    return false;
}

/**
 * @brief Returns whether the Wormhole/Blackhole matmul MOP supports this in0 (SrcB) x in1 (SrcA) tile-shape pair.
 *
 * Supported: in0 1/2/4/8/16/32x32 with in1 32x32 or 32x16, and in0 32x16 or 16x16 with in1 16x32. Rejected:
 * - in0 columns != in1 rows (the contraction dims must match);
 * - in1 shorter than a full 16-row face (MVMUL reads 16 SrcA rows per face);
 * - in1 16x16: no MOP path, it falls into the 32x32 one (32x16 x 16x16 gives wrong results on
 *   Wormhole and Blackhole; also covers the existing 16x16 x 16x16 assert);
 * - in0 with short faces outside a 1x2 face grid (e.g. 1/2/4/8x16): the recorded MOP does not match
 *   the replay length or unpacks fewer faces than the grid has; on Wormhole the math thread hangs
 *   (1/2/4/8x16), on Blackhole the results are wrong. Short faces are allowed in a 1x2 grid only
 *   (the 1/2/4/8/16x32 class), same as Quasar @ref validate_matmul_tensor_shapes_.
 *
 * Differs from the Quasar @ref validate_matmul_tensor_shapes_ on two pairs only: 16x16 x 16x32 (supported
 * here, not on Quasar) and 16x16 x 16x16 (supported on Quasar, rejected here).
 *
 * @param in0_tensor_shape: Tile shape of in0 (loaded to SrcB).
 * @param in1_tensor_shape: Tile shape of in1 (loaded to SrcA).
 */
constexpr bool matmul_supports_tensor_shapes(const TensorShape& in0_tensor_shape, const TensorShape& in1_tensor_shape)
{
    const bool k_dims_match   = in0_tensor_shape.num_faces_c_dim == in1_tensor_shape.num_faces_r_dim;
    const bool in1_full_faces = in1_tensor_shape.face_r_dim == MAX_FACE_R_DIM;
    const bool in1_is_16x16   = (in1_tensor_shape.num_faces_r_dim == 1) && (in1_tensor_shape.num_faces_c_dim == 1);
    const bool in0_faces_ok   = (in0_tensor_shape.face_r_dim == MAX_FACE_R_DIM) ||
                              ((in0_tensor_shape.num_faces_r_dim == 1) && (in0_tensor_shape.num_faces_c_dim == MAX_NUM_FACES_C_DIM));
    return k_dims_match && in1_full_faces && !in1_is_16x16 && in0_faces_ok;
}

// Out of line because C++17 allows no asm (the assert) in a constexpr body.
inline void assert_invalid_legacy_num_faces_()
{
    LLK_ASSERT(false, "num_faces must be one of the valid values: 1, 2, or 4");
}

/**
 * @brief Construct a TensorShape from the legacy (face_r_dim, num_faces) pair.
 *
 * Same argument order, mapping, and limitations as @ref tensor_shape_from_num_faces: num_faces == 2
 * becomes 1x2 (16x32-class), not 2x1 (32x16). Prefer @ref make_tensor_shape for narrow tiles.
 * @note constexpr so a shape built from constants folds away instead of being reloaded per tile.
 */
constexpr TensorShape make_tensor_shape_from_legacy(const std::uint8_t face_r_dim, const std::uint8_t num_faces)
{
    if (!(num_faces == 1 || num_faces == 2 || num_faces == 4))
    {
        assert_invalid_legacy_num_faces_();
    }
    return tensor_shape_from_num_faces(face_r_dim, num_faces);
}

/**
 * @brief @ref make_tensor_shape_from_legacy with a narrow_tile flag: a narrow tile is one face wide (32x16 or 16x16).
 */
constexpr TensorShape make_tensor_shape_from_legacy_narrow(const std::uint8_t face_r_dim, const std::uint8_t num_faces, const bool narrow_tile)
{
    return narrow_tile ? make_tensor_shape(face_r_dim, MAX_FACE_C_DIM, num_faces, 1 /*num_faces_c_dim*/) : make_tensor_shape_from_legacy(face_r_dim, num_faces);
}

/**
 * @brief Build a TensorShape from the legacy (face_r_dim, tile_c_dim, num_faces) pack geometry; one face stays 1x1.
 * @note Asserts num_faces is 1/2/4 and fits the tile width, tile_c_dim is 16 or 32, and face_r_dim is 1/2/4/8/16.
 */
inline TensorShape tensor_shape_from_legacy_pack_geometry(const std::uint32_t face_r_dim, const std::uint32_t tile_c_dim, const std::uint32_t num_faces)
{
    // Checked first: either one would make num_faces_c_dim zero below.
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(tile_c_dim == MAX_FACE_C_DIM || tile_c_dim == MAX_TILE_C_DIM, "tile_c_dim must be 16 or 32");
    const std::uint32_t tile_face_cols  = tile_c_dim / MAX_FACE_C_DIM;
    const std::uint32_t num_faces_c_dim = tile_face_cols < num_faces ? tile_face_cols : num_faces;
    // A 16-wide tile has one face column, so 4 faces would stack into a 4x1 grid no tile has.
    LLK_ASSERT(num_faces / num_faces_c_dim <= MAX_NUM_FACES_R_DIM, "num_faces does not fit the tile width: at most 2 face rows");
    // Range-checked before make_tensor_shape narrows it to uint8_t.
    LLK_ASSERT(face_r_dim <= MAX_FACE_R_DIM && is_valid_face_r_dim(static_cast<std::uint8_t>(face_r_dim)), "face_r_dim must be 1, 2, 4, 8, or 16");
    return make_tensor_shape(face_r_dim, MAX_FACE_C_DIM, num_faces / num_faces_c_dim, num_faces_c_dim);
}

/**
 * @brief Validates shapes for ops that depend on face positioning within a tile.
 *
 * Keep this conservative until larger TensorShape variants have coverage. A tile with more than one
 * face row (32x32, 32x16) must have full 16-row faces; short faces only exist in 1-face-row tiles.
 **/
__attribute__((noinline)) inline bool validate_tensor_shape_tile_dependent_ops_(const TensorShape& tensor_shape)
{
    const std::uint8_t num_faces  = tensor_shape.total_num_faces();
    const std::uint8_t face_r_dim = tensor_shape.face_r_dim;
    const std::uint8_t face_c_dim = tensor_shape.face_c_dim;
    return ((num_faces == 1) || (num_faces == 2) || (num_faces == 4)) && is_valid_face_r_dim(face_r_dim) && (face_c_dim == 16) &&
           ((tensor_shape.num_faces_r_dim == 1) || (face_r_dim == MAX_FACE_R_DIM));
}

/**
 * @brief Whether a tile shape is supported by the SDPA blocked bcast-col SUB path.
 *
 * Stricter than @ref validate_tensor_shape_tile_dependent_ops_ on purpose: the COL face pattern needs
 * two full 16-row faces per face-row (the math walk covers a face-row with four 8-row ops and reads
 * the face-row's first SrcB face twice), so only a 2-face-column grid of full faces works - 32x32
 * (2x2 faces) or 16x32 (1x2 faces). A shape with one face column (32x16) or short faces
 * (face_r_dim < 16) would make the walk write more dest rows than the tile owns.
 *
 * One predicate for all three call sites of the op: Unpack init, Math init, and the math
 * execute that derives the dest slot stride from the same shape, instead of hand-synced copies.
 **/
constexpr bool validate_tensor_shape_sub_bcast_col_custom_(const TensorShape& tensor_shape)
{
    return (tensor_shape.face_r_dim == MAX_FACE_R_DIM) && (tensor_shape.face_c_dim == MAX_FACE_C_DIM) &&
           (tensor_shape.num_faces_c_dim == MAX_NUM_FACES_C_DIM) &&
           ((tensor_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM) || (tensor_shape.num_faces_r_dim == 1));
}

/**
 * @brief Whether a tile has a 2x1 face grid (two face rows, one face column), e.g. a 32x16 tile.
 *
 * Shared by the row broadcast datacopy checks (WH/BH math datacopy init and unpack A init) that do not
 * support this grid, so they stay in sync.
 **/
constexpr bool is_tensor_shape_2x1_face_grid(const TensorShape& tensor_shape)
{
    return (tensor_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM) && (tensor_shape.total_num_faces() == MAX_NUM_FACES_R_DIM);
}

/**
 * @brief Whether the WH unpack A ROW broadcast with acc_to_dest supports a tile shape.
 *
 * Its MOP unpacks SrcB faces 0, 1, 0, 1, so on a 2x1 face grid (32x16) the bottom face is broadcast from
 * tile row 16 instead of row 0: wrong output, not a hang. With asserts on, the math-side ROW datacopy
 * assert on 32x16 stops the core first, so relaxing only this check shows up as a timeout.
 *
 * @param row_broadcast: BType == BroadcastType::ROW.
 * @param acc_to_dest: The acc_to_dest template argument of unpack A.
 * @param tensor_shape: The operand's tile shape.
 **/
constexpr bool is_unpack_A_row_acc_to_dest_supported(const bool row_broadcast, const bool acc_to_dest, const TensorShape& tensor_shape)
{
    return !(row_broadcast && acc_to_dest && is_tensor_shape_2x1_face_grid(tensor_shape));
}

/**
 * @brief Whether matmul unpacks this operand one face at a time.
 *
 * A tile with one row of faces (fewer than 32 rows) is unpacked face by face, so each face lands in its
 * own 16-row slot of the source register. Same rule as the host-side Tile::partial_face (tile height < 32).
 *
 * @param tensor_shape: Operand tile shape.
 */
constexpr bool matmul_unpack_face_by_face(const TensorShape& tensor_shape)
{
    // Same as total_row_dim() < 32 on every valid shape (two face rows means 16-row faces), without a multiply.
    return tensor_shape.num_faces_r_dim < MAX_NUM_FACES_R_DIM;
}
} // namespace ckernel
