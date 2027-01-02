// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cstdint>

#include "llk_math_common.h"
using namespace ckernel;
using namespace ckernel::trisc;
using namespace ckernel::math;

static_assert(MAX_FACE_R_DIM % ELTWISE_MATH_ROWS == 0, "ELTWISE_MATH_ROWS must divide the 16-row face");
constexpr std::uint8_t FULL_TILE_MVMULS_PER_K_FACE = NUM_FACES * (MAX_FACE_R_DIM / ELTWISE_MATH_ROWS);

// Counter increments programmed into one matmul ADDR_MOD slot.
struct _llk_math_matmul_step_t
{
    std::uint8_t src_a;
    std::uint8_t src_b;
    std::uint16_t dest;
};

/**
 * @brief Replay window and per-slot counter increments for one matmul shape.
 *
 * The replay image is a fixed nest. ADDR_MOD_0 applies after every MVMUL, ADDR_MOD_1
 * after every second, ADDR_MOD_2 after every fourth, and ADDR_MOD_3 after every eighth.
 * The active traversal axes fill the slots from ADDR_MOD_0 upward, in the order FPU row
 * group, then column face, then face row. ADDR_MOD_3 always advances K. A shape with
 * fewer active axes leaves the deeper slots inert, and @ref replay_start_idx selects a
 * window that never executes them:
 *
 *   SrcB face_r_dim | output faces (r x c) | ADDR_MOD_0     | ADDR_MOD_1  | ADDR_MOD_2
 *   ----------------+----------------------+----------------+-------------+------------
 *   16              | 2 x 2                | SrcB row group | column face | face row
 *   16              | 1 x 2                | SrcB row group | column face | inert
 *   16              | 2 x 1                | SrcB row group | face row    | inert
 *   16              | 1 x 1                | SrcB row group | inert       | inert
 *   <= 8            | 1 x 2                | SrcA column    | inert       | inert
 *   <= 8            | 1 x 1                | inert          | inert       | inert
 *
 * A sub-16 face_r_dim always comes with num_faces_r_dim == 1, so the two remaining rows
 * of that table are unreachable. See @ref validate_matmul_tensor_shapes_.
 *
 * Every MVMUL writes the next eight destination rows, so ADDR_MOD_0, ADDR_MOD_1, and
 * ADDR_MOD_2 all carry a Dest increment of one FPU row group wherever they execute.
 * ADDR_MOD_3 rewinds Dest to the start of the tile through its carriage return instead.
 */
struct _llk_math_matmul_execution_geometry_t
{
    std::uint8_t replay_start_idx;
    std::uint8_t replay_len;
    std::uint16_t dst_rows_per_tile;
    std::uint16_t dst_tile_row_increment;
    _llk_math_matmul_step_t next_fpu_rows;      ///< ADDR_MOD_0: advance Dest by one FPU row group.
    _llk_math_matmul_step_t next_face;          ///< ADDR_MOD_1: next available face, column before row.
    _llk_math_matmul_step_t next_face_row_incr; ///< ADDR_MOD_2: next row of the output face grid.
    _llk_math_matmul_step_t next_k_face_src;    ///< ADDR_MOD_3: next K face on each of SrcB and SrcA.
    // One flag per slot that uses a carriage return. ADDR_MOD_2 and ADDR_MOD_3 apply theirs
    // to both SrcA and SrcB; ADDR_MOD_1 applies it to SrcB only.
    bool has_next_face;
    bool has_next_face_row;
    bool has_next_k_face;
    bool use_half_face_replay;
};

/**
 * @brief Derives the replay window and address-modifier geometry for matmul.
 *
 * Standard 32x32 operands have four 16x16 faces, two K faces, and two FPU row groups per
 * face. The four output faces therefore require eight MVMULs per K face, giving
 * replay_start_idx = 0 and replay_len = 8 * 2 - 1 = 15. Each output tile occupies
 * 4 * 16 = 64 destination rows.
 *
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param src_b_shape: Input 0/SrcB tile shape.
 * @param src_a_shape: Input 1/SrcA tile shape.
 * @note @ref _llk_math_matmul_execution_geometry_t documents which axis each slot carries
 * at a given shape.
 */
inline _llk_math_matmul_execution_geometry_t _llk_math_matmul_execution_geometry_(
    const std::uint8_t ct_dim, const std::uint8_t rt_dim, const TensorShape src_b_shape, const TensorShape src_a_shape)
{
    LLK_ASSERT(validate_matmul_tensor_shapes_(src_b_shape, src_a_shape), "unsupported SrcB/SrcA TensorShape pair for matmul");

    // output_shape looks redundant, because only its face counts are read. Keep it: it
    // consolidates the three counts into one packed word, and reading them from the two
    // operand structs instead costs 128 bytes per math kernel (measured).
    const TensorShape output_shape =
        make_tensor_shape(src_b_shape.face_r_dim, src_a_shape.face_c_dim, src_b_shape.num_faces_r_dim, src_a_shape.num_faces_c_dim);
    const std::uint8_t face_rows          = src_b_shape.face_r_dim < MAX_FPU_ROWS ? MAX_FPU_ROWS : src_b_shape.face_r_dim;
    const std::uint16_t dst_rows_per_tile = static_cast<std::uint16_t>(output_shape.total_num_faces()) * face_rows;
    const std::uint8_t num_k_faces        = src_b_shape.num_faces_c_dim;
    const std::uint8_t face_row_passes    = face_rows / ELTWISE_MATH_ROWS;
    const std::uint8_t mvmuls_per_k_face  = output_shape.total_num_faces() * face_row_passes;

    // Which traversal axes this shape leaves active. A face holds one or two FPU row
    // groups, and has_row_faces implies two of them: a sub-16 face_r_dim forces
    // num_faces_r_dim == 1, so no shape has row faces and a single row group. The slot
    // predicates below lean on that implication.
    //
    // Keep these predicates named. Each is read two to five times, and substituting them
    // at their use sites costs 204 bytes per math kernel (measured): the compiler reloads
    // and re-compares the shape word at every site instead of once here.
    const bool face_has_two_row_groups  = face_rows > ELTWISE_MATH_ROWS;
    const bool has_column_faces         = output_shape.num_faces_c_dim == MAX_NUM_FACES_C_DIM;
    const bool has_row_faces            = output_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM;
    const std::int32_t src_b_row_stride = face_rows * num_k_faces;

    // A single-row-group face has no SrcB row group to step, so SrcA takes the column face
    // instead. Dest advances one row group either way: every MVMUL writes ELTWISE_MATH_ROWS rows.
    const std::int32_t fpu_rows_src_a = !face_has_two_row_groups && has_column_faces ? MAX_FACE_C_DIM : 0;
    const std::int32_t fpu_rows_src_b = face_has_two_row_groups ? ELTWISE_MATH_ROWS : 0;
    const std::int32_t fpu_rows_dest  = face_has_two_row_groups || has_column_faces ? ELTWISE_MATH_ROWS : 0;

    // Slot assignment, innermost first. The column face outranks the face row. Because
    // has_row_faces implies face_has_two_row_groups, the face row is active exactly when
    // there are row faces and no column face.
    const bool next_face_is_column = face_has_two_row_groups && has_column_faces;
    const bool next_face_is_row    = has_row_faces && !has_column_faces;
    const bool has_next_face       = next_face_is_column || next_face_is_row;
    const std::int32_t face_src_a  = next_face_is_column ? MAX_FACE_C_DIM : 0;
    const std::int32_t face_src_b  = next_face_is_row ? src_b_row_stride : 0;
    const std::int32_t face_dest   = has_next_face ? ELTWISE_MATH_ROWS : 0;

    const bool has_next_face_row      = has_column_faces && has_row_faces;
    const std::int32_t face_row_src_b = has_next_face_row ? src_b_row_stride : 0;
    const std::int32_t face_row_dest  = has_next_face_row ? ELTWISE_MATH_ROWS : 0;

    const bool has_next_k_face      = num_k_faces > 1;
    const std::int32_t k_face_src_a = has_next_k_face ? MAX_FACE_C_DIM * output_shape.num_faces_c_dim : 0;
    // The SrcB counter wraps modulo 64. Encode negative increments as 6-bit two's complement.
    const std::int32_t k_face_src_b = has_next_k_face ? face_rows - (has_row_faces ? src_b_row_stride : 0) : 0;

    return _llk_math_matmul_execution_geometry_t {
        .replay_start_idx       = static_cast<std::uint8_t>(FULL_TILE_MVMULS_PER_K_FACE - mvmuls_per_k_face),
        .replay_len             = static_cast<std::uint8_t>(mvmuls_per_k_face * num_k_faces - 1),
        .dst_rows_per_tile      = dst_rows_per_tile,
        .dst_tile_row_increment = static_cast<std::uint16_t>((ct_dim >= rt_dim ? 1 : ct_dim) * dst_rows_per_tile),
        .next_fpu_rows =
            {
                .src_a = static_cast<std::uint8_t>(fpu_rows_src_a),
                .src_b = static_cast<std::uint8_t>(0x3F & fpu_rows_src_b),
                .dest  = static_cast<std::uint16_t>(fpu_rows_dest),
            },
        .next_face =
            {
                .src_a = static_cast<std::uint8_t>(face_src_a),
                .src_b = static_cast<std::uint8_t>(0x3F & face_src_b),
                .dest  = static_cast<std::uint16_t>(face_dest),
            },
        .next_face_row_incr =
            {
                .src_a = 0,
                .src_b = static_cast<std::uint8_t>(0x3F & face_row_src_b),
                .dest  = static_cast<std::uint16_t>(face_row_dest),
            },
        .next_k_face_src =
            {
                .src_a = static_cast<std::uint8_t>(k_face_src_a),
                .src_b = static_cast<std::uint8_t>(0x3F & k_face_src_b),
                .dest  = 0,
            },
        .has_next_face        = has_next_face,
        .has_next_face_row    = has_next_face_row,
        .has_next_k_face      = has_next_k_face,
        .use_half_face_replay = FPU_SPLITS_DEST_ROW_GROUP && face_rows == MAX_FPU_ROWS,
    };
}

/**
 * @brief Initializes addrmod for matrix multiply operation.
 *
 * Non-2x matmul derives its four per-slot steps from geometry. The 2x path retains its fixed layout.
 *
 * @tparam ENABLE_2X_FORMAT: When true, programs addr_mods for the MXFP4_2x non-DI MOP variant.
 * The variant uses 8 MVMULs for A0/A1 and B0/B1. SrcA uses MxFp4_2x_A/B for the 2x sub-element expansion.
 * @param fidelity: Resolved source-format phase schedule.
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 * @param geometry: Replay and address-modifier geometry from @ref _llk_math_matmul_execution_geometry_.
 */
template <bool ENABLE_2X_FORMAT = false>
inline void _llk_math_matmul_addrmod_(
    const MathFidelitySchedule fidelity, const std::uint8_t ct_dim, const std::uint8_t rt_dim, const _llk_math_matmul_execution_geometry_t& geometry)
{
    if constexpr (ENABLE_2X_FORMAT)
    {
        const std::uint16_t num_tile_incr = (ct_dim >= rt_dim) ? 64 : ct_dim * 64;
        // Non-DI 2x traversal (mirrors the DI X2 (srca,srcb,dest) sequence), one FPU row group
        // per MVMUL. With an 8-row FPU:
        //   #0 (0, 0, 0)     #1 (0, 8, 8)
        //   #2 (16, 0,16)    #3 (16, 8,24)
        //   #4 (0,16,32)     #5 (0,24,40)
        //   #6 (16,16,48)    #7 (16,24,56)
        // SrcB needs two distinct "wrap" targets (0 then 16). We exploit RWC_SrcB_Cr:
        // at #1->#2 it is still 0 so srcb cr=1 wraps to 0; at #3->#4 we pump it up to
        // 16 via {cr=1, incr=16}; at #5->#6 srcb cr=1 then wraps to 16.

        // Common in-replay step (used within each face pair).
        addr_mod_t {
            .srca = {.incr = 0, .clr = 0, .cr = 0},
            .srcb = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
            .dest = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        }
            .set(ADDR_MOD_0);

        // #1 -> #2: srca steps to A1, srcb wraps back to 0 (RWC_SrcB_Cr is 0 here).
        addr_mod_t {
            .srca = {.incr = 16, .clr = 0, .cr = 0},
            .srcb = {.incr = 0, .clr = 0, .cr = 1},
            .dest = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        }
            .set(ADDR_MOD_1);

        // #3 -> #4: srca wraps back to 0, srcb advances RWC_SrcB_Cr from 0 to 16 in
        // the same step ({cr=1, incr=16} -> srcb = 0+16 = 16, RWC_SrcB_Cr := 16).
        addr_mod_t {
            .srca = {.incr = 0, .clr = 0, .cr = 1},
            .srcb = {.incr = 16, .clr = 0, .cr = 1},
            .dest = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        }
            .set(ADDR_MOD_2);

        // #5 -> #6: srca steps to A1, srcb wraps to RWC_SrcB_Cr (= 16 now).
        addr_mod_t {
            .srca = {.incr = 16, .clr = 0, .cr = 0},
            .srcb = {.incr = 0, .clr = 0, .cr = 1},
            .dest = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        }
            .set(ADDR_MOD_3);

        // matmul_op (intermediate fidelity phase): reset src registers, snap dest
        // back to start of this tile, advance fidelity counter.
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 0},
            .srcb     = {.incr = 0, .clr = 1, .cr = 0},
            .dest     = {.incr = 0, .clr = 0, .cr = 1},
            .fidelity = {.incr = fidelity.phase_increment, .clr = 0},
        }
            .set(ADDR_MOD_4);

        // matmul_op_last: end-of-tile, advance dest to next tile, clear fidelity.
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 0},
            .srcb     = {.incr = 0, .clr = 1, .cr = 0},
            .dest     = {.incr = num_tile_incr, .clr = 0, .cr = 1},
            .fidelity = {.incr = 0, .clr = 1},
        }
            .set(ADDR_MOD_5);
        return;
    }

    // Advance Dest by one FPU row group. This slot never uses a carriage return.
    addr_mod_t {
        .srca = {.incr = geometry.next_fpu_rows.src_a, .clr = 0, .cr = 0},
        .srcb = {.incr = geometry.next_fpu_rows.src_b, .clr = 0, .cr = 0},
        .dest = {.incr = geometry.next_fpu_rows.dest, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);

    // Advance to the next available face, the column face when present and the row face
    // otherwise. SrcB CR discards the row-group step taken by ADDR_MOD_0.
    addr_mod_t {
        .srca = {.incr = geometry.next_face.src_a, .clr = 0, .cr = 0},
        .srcb = {.incr = geometry.next_face.src_b, .clr = 0, .cr = geometry.has_next_face},
        .dest = {.incr = geometry.next_face.dest, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_1);

    // Advance to the next row of the output face grid: rewind the SrcA column face and
    // rebase SrcB one row of faces down.
    addr_mod_t {
        .srca = {.incr = geometry.next_face_row_incr.src_a, .clr = 0, .cr = geometry.has_next_face_row},
        .srcb = {.incr = geometry.next_face_row_incr.src_b, .clr = 0, .cr = geometry.has_next_face_row},
        .dest = {.incr = geometry.next_face_row_incr.dest, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_2);

    // Advance both sources one K face and rewind Dest to the start of the tile.
    addr_mod_t {
        .srca = {.incr = geometry.next_k_face_src.src_a, .clr = 0, .cr = geometry.has_next_k_face},
        .srcb = {.incr = geometry.next_k_face_src.src_b, .clr = 0, .cr = geometry.has_next_k_face},
        .dest = {.incr = geometry.next_k_face_src.dest, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_3);

    // This address modifier ends a fidelity phase.
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0},
    }
        .set(ADDR_MOD_4);

    // This address modifier ends the tile.
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = geometry.dst_tile_row_increment, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_5);
}

/**
 * @brief Initializes addrmod for matrix multiply operation using the direct-indexing instruction variant.
 *
 * @param fidelity: Resolved source-format phase schedule.
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 */
inline void _llk_math_matmul_di_addrmod_(const MathFidelitySchedule fidelity, std::uint8_t ct_dim, std::uint8_t rt_dim)
{
    const std::uint16_t num_tile_incr = (ct_dim >= rt_dim) ? 64 : ct_dim * 64;

    // Direct indexing supplies absolute srcb/srca/dest indices in each MVMULDI, so the
    // replayed instructions (which all select ADDR_MOD_0) must apply no auto-increment.
    // Program it explicitly: otherwise ADDR_MOD_0 is inherited from a prior matmul kernel
    // (e.g. a regular MVMUL matmul leaves dest/srcb +=8), perturbing the dest addressing.
    addr_mod_t {
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);

    // only increment fidelity if we have more fidelity phases
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 0, .cr = 0},
        .srcb     = {.incr = 0, .clr = 0, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 0},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0},
    }
        .set(ADDR_MOD_1);

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 0, .cr = 0},
        .srcb     = {.incr = 0, .clr = 0, .cr = 0},
        .dest     = {.incr = num_tile_incr, .clr = 0, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_2);
}

/**
 * @brief Returns the number of MVMULs recorded into the matmul replay image.
 *
 * One less than the total MVMUL count. The closing MVMUL of the Tile x Tile operation is issued from
 * outside the replay buffer by the MOP in @ref _llk_math_matmul_mop_config_, or directly from the
 * RISC core in the experimental no-MOP path.
 *
 * @tparam ENABLE_2X_FORMAT: Select the 2x traversal, half the MVMULs of the plain one.
 */
template <bool ENABLE_2X_FORMAT>
inline constexpr std::uint32_t _llk_math_matmul_replay_buf_len_()
{
    return (ENABLE_2X_FORMAT ? FULL_TILE_MVMULS_PER_K_FACE : MAX_NUM_FACES_C_DIM * FULL_TILE_MVMULS_PER_K_FACE) - 1;
}

template <std::uint32_t NUM_ROWS>
inline void _llk_math_matmul_emit_rows_()
{
#pragma GCC unroll 4
    for ([[maybe_unused]] const auto row : fpu_row_offsets<NUM_ROWS>())
    {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    }
}

/**
 * @brief Records the standard or 2x MVMUL image into replay buffer slot 0.
 *
 * Standard matmul records the full K-outer image, or a dedicated half-face image for narrow-FPU tiny tiles.
 *
 * @tparam ENABLE_2X_FORMAT: When true, records the non-DI MXFP4_2x variant.
 * The variant uses a 7-MVMUL replay for A0/A1 and B0/B1. SrcA uses MxFp4_2x_A/B for the 2x sub-element expansion.
 * @note Call @ref _llk_math_matmul_addrmod_ with the matching template args first, the recorded MVMULs select its addrmod slots.
 */
template <bool ENABLE_2X_FORMAT>
inline void _llk_math_matmul_load_replay_(const bool use_half_face_replay = false)
{
    // in0 - loaded to SrcB
    // in1 - loaded to SrcA
    // Unpacker accounts for transposing if required.
    // if TRANSPOSE_EN = true, unpacker loads f0/f2/f1/f3
    // else, unpacker loads f0/f1/f2/f3
    // Math LLKs do not need any transpose handling for Quasar
    constexpr std::uint32_t replay_buf_len = _llk_math_matmul_replay_buf_len_<ENABLE_2X_FORMAT>();

    if constexpr (ENABLE_2X_FORMAT)
    {
        // Non-DI 2x: half the face pairs of the plain image (SrcA expands two datums per element), so
        // one K face covers the tile: 8 MVMULs per tile on an 8-row FPU, 16 on a 4-row FPU.
        // (srca,srcb,dest) sequence mirrors the DI X2 path, shown for 8 rows:
        //   #0 (0,  0,  0)  B0[0:7]*A0
        //   #1 (0,  8,  8)  B0[8:15]*A0
        //   #2 (16, 0, 16)  B0[0:7]*A1     <- ADDR_MOD_1 (srca+=16, srcb cr->0)
        //   #3 (16, 8, 24)  B0[8:15]*A1
        //   #4 (0, 16, 32)  B1[0:7]*A0     <- ADDR_MOD_2 (srca cr->0, srcb cr+=16 lifts RWC_SrcB_Cr to 16)
        //   #5 (0, 24, 40)  B1[8:15]*A0
        //   #6 (16,16, 48)  B1[0:7]*A1     <- ADDR_MOD_3 (srca+=16, srcb cr->16)
        //   #7 (16,24, 56)  B1[8:15]*A1    <- matmul_op (ADDR_MOD_4) / matmul_op_last (ADDR_MOD_5)
        load_replay_buf<0, replay_buf_len>(
            []
            {
                constexpr std::uint32_t IN_FACE_ROWS = FACE_R_DIM - ELTWISE_MATH_ROWS;

                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_3, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
            });
    }
    else
    {
        if constexpr (FPU_SPLITS_DEST_ROW_GROUP)
        {
            if (use_half_face_replay)
            {
                // Slots 12..18 preserve the geometry-derived suffixes while transitioning
                // an eight-row physical face after two four-row MVMULs.
                load_replay_buf<12, 7>(
                    []
                    {
                        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
                        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
                        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_3, 0);
                        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
                        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
                    });
                return;
            }
        }

        // Each face pair ends with a transition, except the final pair whose last MVMUL comes from the MOP or no-MOP caller.
        load_replay_buf<0, replay_buf_len>(
            []
            {
                constexpr std::uint32_t IN_FACE_ROWS = FACE_R_DIM - ELTWISE_MATH_ROWS;

                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_3, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                _llk_math_matmul_emit_rows_<IN_FACE_ROWS>();
            });
    }
}

/**
 * @brief Initializes mop config for matrix multiply operation.
 *
 * Input 0 dim = [rt_dim, 1], Input 1 dim = [1, ct_dim]; output is a matrix block of dimension [rt_dim, ct_dim].
 * For DstSync::SyncHalf: ct_dim * rt_dim <= 8 tiles in a 16-bit format, ct_dim * rt_dim <= 4 tiles in a 32-bit format.
 * For DstSync::SyncFull: ct_dim * rt_dim <= 16 tiles in a 16-bit format, ct_dim * rt_dim <= 8 tiles in a 32-bit format.
 *
 * Runs one replay plus one completion MVMUL per fidelity phase, replacing the final phase completion
 * with the tile completion. Standard matmul selects a geometry-dependent window from the K-outer image.
 * MXFP4_2x replays its full image.
 *
 * @tparam ENABLE_2X_FORMAT: When true, emits the non-DI MXFP4_2x variant.
 * The variant uses a 7-MVMUL replay for A0/A1 and B0/B1. SrcA uses MxFp4_2x_A/B for the 2x sub-element expansion.
 * @param fidelity: Resolved source-format phase schedule.
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 * @param geometry: Replay window and destination strides from @ref _llk_math_matmul_execution_geometry_.
 */
template <bool ENABLE_2X_FORMAT = false>
inline void _llk_math_matmul_mop_config_(
    const MathFidelitySchedule fidelity, const std::uint8_t ct_dim, const std::uint8_t rt_dim, const _llk_math_matmul_execution_geometry_t& geometry)
{
    const std::uint32_t FIDELITY_PHASES = fidelity.phase_count;

    const bool reuse_a = ct_dim >= rt_dim;

    constexpr std::uint32_t replay_buf_len = _llk_math_matmul_replay_buf_len_<ENABLE_2X_FORMAT>();

    _llk_math_matmul_load_replay_<ENABLE_2X_FORMAT>(geometry.use_half_face_replay);

    const std::uint32_t replay_start_idx = ENABLE_2X_FORMAT ? 0 : geometry.replay_start_idx;
    const std::uint32_t replay_len       = ENABLE_2X_FORMAT ? replay_buf_len : geometry.replay_len;
    LLK_ASSERT(replay_len > 0 && replay_start_idx + replay_len <= replay_buf_len, "matmul replay range exceeds the replay image");
    constexpr std::uint32_t phase_done_mvmul = TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
    const std::uint32_t tile_done_mvmul      = reuse_a ? TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_5, 0) : TT_OP_MVMUL(p_setrwc::CLR_B, 0, ADDR_MOD_5, 0);

    ckernel_template temp(1, FIDELITY_PHASES, TT_OP_REPLAY(replay_start_idx, replay_len, 0, 0, 0, 0), phase_done_mvmul);
    temp.set_last_outer_loop_instr(tile_done_mvmul);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Phase-major two-tile schedule for a 16-row SrcB face (two FPU row groups per face, one row of faces, two K faces).
 *
 * Per fidelity phase, eight MVMULs as (tile, K, row group): (t0,K0,g0) (t0,K0,g1) (t1,K0,g0) (t1,K0,g1)
 * (t0,K1,g0) (t0,K1,g1) (t1,K1,g0) (t1,K1,g1). SrcA rows: t0 K0/K1 = 0/16, t1 K0/K1 = 32/48. SrcB rows: K0 = 0/8, K1 = 16/24.
 * Dest rows: t0 = 0/8, t1 = 16/24. The same Dest rows recur four MVMULs apart instead of back to back.
 * Seven MVMULs are replayed; the closing one comes from the MOP.
 */
inline void _llk_math_matmul_tile_group_setup_two_row_groups_(const MathFidelitySchedule fidelity, const std::uint8_t tile_group)
{
    // Next row group of the same face: SrcB and Dest move down eight rows.
    addr_mod_t {
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        .dest = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);

    // Next tile (same K face): SrcB rewinds one row group (6-bit wrap), SrcA moves one tile, Dest moves down eight rows.
    addr_mod_t {
        .srca = {.incr = 32, .clr = 0, .cr = 0},
        .srcb = {.incr = static_cast<std::uint8_t>(0x3F & (64 - ELTWISE_MATH_ROWS)), .clr = 0, .cr = 0},
        .dest = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_1);

    // (t1,K0,g1) -> (t0,K1,g0): SrcA rewinds via cr+16 (0 -> 16), SrcB 8 -> 16, Dest returns to the group base.
    addr_mod_t {
        .srca = {.incr = MAX_FACE_R_DIM, .clr = 0, .cr = 1},
        .srcb = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_2);

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0},
    }
        .set(ADDR_MOD_4);

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = static_cast<std::uint16_t>(tile_group * 2 * ELTWISE_MATH_ROWS), .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_5);

    load_replay_buf<24, 7>(
        []
        {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        });

    constexpr std::uint32_t phase_done_mvmul = TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
    constexpr std::uint32_t tile_done_mvmul  = TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_5, 0);
    ckernel_template temp(1, fidelity.phase_count, TT_OP_REPLAY(24, 7, 0, 0, 0, 0), phase_done_mvmul);
    temp.set_last_outer_loop_instr(tile_done_mvmul);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Phase-major four-tile schedule for 16x16 SrcB and SrcA (one face, two FPU row groups, one K face).
 *
 * Single-face 16x16 grouped setup for tile_group == 2 or 4 (both reuse_a and symmetric rt_dim > ct_dim).
 * Replays (2 * tile_group - 1) MVMULs across (tile, row group) pairs; the closing MVMUL comes from the MOP.
 */
inline void _llk_math_matmul_tile_group_setup_one_face_(
    const MathFidelitySchedule fidelity, const std::uint8_t tile_group, const bool reuse_a, const std::uint8_t ct_dim)
{
    const std::uint16_t tile_dest_stride = static_cast<std::uint16_t>((reuse_a ? 1u : ct_dim) * MAX_FACE_R_DIM);
    // (tN,g0) -> (tN,g1): SrcB and Dest move down one row group.
    addr_mod_t {
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        .dest = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);

    // (tN,g1) -> (tN+1,g0): advance the streamed source (SrcA if reuse_a, else SrcB) to the next packed tile.
    addr_mod_t {
        .srca = {.incr = static_cast<std::uint8_t>(reuse_a ? MAX_FACE_R_DIM : 0), .clr = 0, .cr = 0},
        .srcb = {.incr = static_cast<std::uint8_t>(reuse_a ? (0x3F & (64 - ELTWISE_MATH_ROWS)) : ELTWISE_MATH_ROWS), .clr = 0, .cr = 0},
        .dest = {.incr = static_cast<std::uint16_t>(tile_dest_stride - ELTWISE_MATH_ROWS), .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_1);

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0},
    }
        .set(ADDR_MOD_4);

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = static_cast<std::uint16_t>(tile_group * tile_dest_stride), .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_5);

    const std::uint32_t replay_len = static_cast<std::uint32_t>(2 * tile_group - 1);
    if (tile_group == 4)
    {
        load_replay_buf<24, 7>(
            []
            {
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            });
    }
    else
    {
        load_replay_buf<24, 3>(
            []
            {
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            });
    }

    constexpr std::uint32_t phase_done_mvmul = TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
    const std::uint32_t tile_done_mvmul      = TT_OP_MVMUL(reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B, 0, ADDR_MOD_5, 0);
    ckernel_template temp(1, fidelity.phase_count, TT_OP_REPLAY(24, replay_len, 0, 0, 0, 0), phase_done_mvmul);
    temp.set_last_outer_loop_instr(tile_done_mvmul);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Programs the phase-major two-tile matmul schedule (see @ref matmul_tile_group_size_).
 *
 * SrcA holds [t0 K0, t0 K1, t1 K0, t1 K1] at rows 0/16/32/48 and SrcB holds the tiny K faces at rows 0/8.
 * Dispatches grouped matmul setups: single-face 16x16 (tile_group 2 or 4, symmetric reuse_a / rt > ct),
 * 16-row SrcB two-row-group (tile_group 2), or tiny SrcB (<= 8 rows, tile_group 2) replaying 3 MVMULs.
 *
 * @param fidelity: Resolved source-format phase schedule.
 * @param tile_group: Streamed tiles per MOP launch (2 or 4).
 * @param src_b_shape: Input 0 (SrcB) tile shape.
 * @param src_a_shape: Input 1 (SrcA) tile shape.
 * @param ct_dim: Output columns in tiles.
 * @param rt_dim: Output rows in tiles.
 */
inline void _llk_math_matmul_tile_group_setup_(
    const MathFidelitySchedule fidelity,
    const std::uint8_t tile_group,
    const TensorShape& src_b_shape,
    const TensorShape& src_a_shape,
    const std::uint8_t ct_dim,
    const std::uint8_t rt_dim)
{
    const bool one_face = (src_b_shape.face_r_dim == 16 && src_b_shape.total_num_faces() == 1 && src_a_shape.face_r_dim == 16 && src_a_shape.total_num_faces() == 1);
    if (one_face)
    {
        _llk_math_matmul_tile_group_setup_one_face_(fidelity, tile_group, ct_dim >= rt_dim, ct_dim);
        return;
    }
    if (src_b_shape.face_r_dim > ELTWISE_MATH_ROWS)
    {
        _llk_math_matmul_tile_group_setup_two_row_groups_(fidelity, tile_group);
        return;
    }

    // (t0,K0) -> (t1,K0) and (t0,K1) -> (t1,K1): next tile's face, next Dest row group.
    addr_mod_t {
        .srca = {.incr = 32, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);

    // (t1,K0) -> (t0,K1): SrcA rewinds via cr+16 (0 -> 16), SrcB moves to K1, Dest returns to the group base.
    addr_mod_t {
        .srca = {.incr = MAX_FACE_R_DIM, .clr = 0, .cr = 1},
        .srcb = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_1);

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0},
    }
        .set(ADDR_MOD_4);

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = static_cast<std::uint16_t>(tile_group * ELTWISE_MATH_ROWS), .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_5);

    load_replay_buf<24, 3>(
        []
        {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        });

    constexpr std::uint32_t phase_done_mvmul = TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
    constexpr std::uint32_t tile_done_mvmul  = TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_5, 0);
    ckernel_template temp(1, fidelity.phase_count, TT_OP_REPLAY(24, 3, 0, 0, 0, 0), phase_done_mvmul);
    temp.set_last_outer_loop_instr(tile_done_mvmul);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

template <std::uint32_t SRC_B, std::uint32_t SRC_A, std::uint32_t DEST, std::uint32_t NUM_ROWS = FACE_R_DIM>
inline void _llk_math_matmul_di_emit_face_()
{
#pragma GCC unroll 4
    for (const auto row : fpu_row_offsets<NUM_ROWS>())
    {
        const auto offset = row / 4; // Direct-indexing addresses use four-row units.
        TTI_MVMULDI(p_setrwc::CLR_NONE, 0, SRC_B + offset, SRC_A, 0, DEST + offset);
    }
}

/**
 * @brief Initializes mop config for matrix multiply operation using the direct-indexing instruction variant.
 *
 * For DstSync::SyncHalf: ct_dim * rt_dim <= 8 tiles in a 16-bit format, ct_dim * rt_dim <= 4 tiles in a 32-bit format.
 * For DstSync::SyncFull: ct_dim * rt_dim <= 16 tiles in a 16-bit format, ct_dim * rt_dim <= 8 tiles in a 32-bit format.
 *
 * @tparam ENABLE_2X_FORMAT: Select the 2x-format face traversal.
 * @param fidelity: Resolved source-format phase schedule.
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 */
template <bool ENABLE_2X_FORMAT>
inline void _llk_math_matmul_di_mop_config_(const MathFidelitySchedule fidelity, std::uint8_t ct_dim, std::uint8_t rt_dim)
{
    // in0 - loaded to SrcB
    // in1 - loaded to SrcA
    // Unpacker accounts for transposing if required.
    // if TRANSPOSE_EN = true, unpacker loads f0/f2/f1/f3
    // else, unpacker loads f0/f1/f2/f3
    // Math LLKs do not need any transpose handling for Quasar
    const std::uint32_t FIDELITY_PHASES = fidelity.phase_count;
    const bool reuse_a                  = ct_dim >= rt_dim;

    constexpr std::uint32_t FACE_PAIRS     = ENABLE_2X_FORMAT ? 4 : 8;
    constexpr std::uint32_t OPS_PER_FACE   = FACE_R_DIM / ELTWISE_MATH_ROWS;
    constexpr std::uint32_t replay_buf_len = FACE_PAIRS * OPS_PER_FACE - 1;

    // The MOP supplies the final row group of the final face pair.
    constexpr std::uint32_t REPLAY_ROWS = FACE_R_DIM - ELTWISE_MATH_ROWS;

    if constexpr (ENABLE_2X_FORMAT)
    {
        load_replay_buf<0, replay_buf_len>(
            []
            {
                // [B0] x [A0 A1]
                _llk_math_matmul_di_emit_face_<0x0, 0x0, 0x0>();
                _llk_math_matmul_di_emit_face_<0x0, 0x4, 0x4>();

                // [B1] x [A0 A1]
                _llk_math_matmul_di_emit_face_<0x4, 0x0, 0x8>();
                _llk_math_matmul_di_emit_face_<0x4, 0x4, 0xC, REPLAY_ROWS>();
            });
    }
    else
    {
        load_replay_buf<0, replay_buf_len>(
            []
            {
                // [B0] x [A0 A1]
                _llk_math_matmul_di_emit_face_<0x0, 0x0, 0x0>();
                _llk_math_matmul_di_emit_face_<0x0, 0x4, 0x4>();

                // [B2] x [A0 A1]
                _llk_math_matmul_di_emit_face_<0x8, 0x0, 0x8>();
                _llk_math_matmul_di_emit_face_<0x8, 0x4, 0xC>();

                // [B1] x [A2 A3] (Accumulates to the result of [B0] x [A0 A1] )
                _llk_math_matmul_di_emit_face_<0x4, 0x8, 0x0>();
                _llk_math_matmul_di_emit_face_<0x4, 0xC, 0x4>();

                // [B3] x [A2 A3] (Accumulates to the result of [B2] x [A0 A1]  )
                _llk_math_matmul_di_emit_face_<0xC, 0x8, 0x8>();
                _llk_math_matmul_di_emit_face_<0xC, 0xC, 0xC, REPLAY_ROWS>();
            });
    }

    constexpr std::uint32_t LAST_ROW_OFFSET = REPLAY_ROWS / 4;
    constexpr std::uint32_t FINAL_SRC_B     = (ENABLE_2X_FORMAT ? 0x4 : 0xC) + LAST_ROW_OFFSET;
    constexpr std::uint32_t FINAL_SRC_A     = ENABLE_2X_FORMAT ? 0x4 : 0xC;
    constexpr std::uint32_t FINAL_DEST      = 0xC + LAST_ROW_OFFSET;

    constexpr std::uint32_t matmul_op  = TT_OP_MVMULDI(p_setrwc::CLR_NONE, 0, FINAL_SRC_B, FINAL_SRC_A, ADDR_MOD_1, FINAL_DEST);
    const std::uint32_t matmul_op_last = reuse_a ? TT_OP_MVMULDI(p_setrwc::CLR_A, 0, FINAL_SRC_B, FINAL_SRC_A, ADDR_MOD_2, FINAL_DEST)
                                                 : TT_OP_MVMULDI(p_setrwc::CLR_B, 0, FINAL_SRC_B, FINAL_SRC_A, ADDR_MOD_2, FINAL_DEST);

    ckernel_template temp(1 /* outer loop */, FIDELITY_PHASES, TT_OP_REPLAY(0, replay_buf_len, 0, 0, 0, 0), matmul_op);
    temp.set_last_outer_loop_instr(matmul_op_last);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Initializes addrmod and config for matrix multiply operation of Input 0 * Input 1 -> SrcB * SrcA.
 *
 * Input 0 dim = [rt_dim, 1], Input 1 dim = [1, ct_dim]; output is a matrix block of dimension [rt_dim, ct_dim].
 * For DstSync::SyncHalf: ct_dim * rt_dim <= 8 tiles in a 16-bit format, ct_dim * rt_dim <= 4 tiles in a 32-bit format.
 * For DstSync::SyncFull: ct_dim * rt_dim <= 16 tiles in a 16-bit format, ct_dim * rt_dim <= 8 tiles in a 32-bit format.
 * Standard MOP matmul supports the validated tiny-tile pairs. Direct-indexing and 2x remain full-tile only.
 *
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam ENABLE_DIRECT_INDEXING: Enable direct indexing matrix multiplication
 * @tparam ENABLE_2X_FORMAT: Enable matrix multiplication with MXFP_2X mode (double the performance)
 * @param src_a_format: Effective SrcA register format (input 1).
 * @param src_b_format: Effective SrcB register format (input 0).
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 * @param src_b_shape: Input 0/SrcB tile shape.
 * @param src_a_shape: Input 1/SrcA tile shape.
 * @param tile_group: Output tiles per MOP launch (see @ref matmul_tile_group_size_); pass the same value to @ref _llk_math_matmul_block_ and the unpack init.
 * @note On the unpack thread, pair with @ref _llk_unpack_matmul_init_ (T0); on the pack thread, pair with @ref _llk_pack_init_ (T2).
 * @note @ref _llk_math_matmul_tile_ or @ref _llk_math_matmul_block_ runs the configured matmul with matching template args.
 * @note Pass the source register formats: init lowers the fidelity to the highest one they can use and skips phases they cannot use.
 *       Run init again whenever either format changes.
 */

template <ckernel::MathFidelity MATH_FIDELITY_TYPE, bool ENABLE_DIRECT_INDEXING = false, bool ENABLE_2X_FORMAT = false>
inline void _llk_math_matmul_init_(
    const DataFormat src_a_format,
    const DataFormat src_b_format,
    const std::uint8_t ct_dim,
    const std::uint8_t rt_dim,
    const TensorShape src_b_shape = DEFAULT_TENSOR_SHAPE,
    const TensorShape src_a_shape = DEFAULT_TENSOR_SHAPE,
    const std::uint8_t tile_group = 1)
{
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    if constexpr (ENABLE_DIRECT_INDEXING || ENABLE_2X_FORMAT)
    {
        LLK_ASSERT(
            src_b_shape.face_r_dim == MAX_FACE_R_DIM && src_b_shape.total_num_faces() == NUM_FACES && src_a_shape.face_r_dim == MAX_FACE_R_DIM &&
                src_a_shape.total_num_faces() == NUM_FACES,
            "direct-indexing and 2x matmul support exact 16x16-face, 2x2 operand shapes only");
    }

    if constexpr (ENABLE_DIRECT_INDEXING)
    {
        LLK_ASSERT(tile_group == 1, "direct-indexing matmul does not support tile_group > 1");
        _llk_math_matmul_di_addrmod_(fidelity, ct_dim, rt_dim);
        _llk_math_matmul_di_mop_config_<ENABLE_2X_FORMAT>(fidelity, ct_dim, rt_dim);
        _set_tile_shape_idx_gpr_(NUM_FACES * MAX_FACE_R_DIM);
    }
    else
    {
        const _llk_math_matmul_execution_geometry_t geometry = _llk_math_matmul_execution_geometry_(ct_dim, rt_dim, src_b_shape, src_a_shape);
        if (tile_group > 1)
        {
            LLK_ASSERT(
                tile_group == matmul_tile_group_size_(ct_dim, rt_dim, src_b_shape, src_a_shape) && !ENABLE_2X_FORMAT,
                "unsupported matmul tile group");
            _llk_math_matmul_tile_group_setup_(fidelity, tile_group, src_b_shape, src_a_shape, ct_dim, rt_dim);
        }
        else
        {
            _llk_math_matmul_addrmod_<ENABLE_2X_FORMAT>(fidelity, ct_dim, rt_dim, geometry);
            _llk_math_matmul_mop_config_<ENABLE_2X_FORMAT>(fidelity, ct_dim, rt_dim, geometry);
        }
        _set_tile_shape_idx_gpr_(geometry.dst_rows_per_tile);
    }

    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Does matrix multiply operation of Input 0 * Input 1 -> SrcB * SrcA for a single tile.
 *
 * Input 0 = 1 tile -> SrcB reg, Input 1 = 1 tile -> SrcA reg, output = 1 tile -> Dst reg at specified dst_index.
 *
 * @param dst_index: Tile index in destination register. For DstSync::SyncHalf: values = [0-7] for 16-bit formats, values = [0-3] for 32-bit formats. For
 * DstSync::SyncFull: values = [0-15] for 16-bit formats, values = [0-7] for 32-bit formats
 * @note Call @ref _llk_math_matmul_init_ with matching template args before this function.
 */
inline void _llk_math_matmul_tile_(const std::uint32_t dst_index)
{
    _set_dst_write_addr_by_rows_(dst_index);
    ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_ABD_F);
}

/**
 * @brief Programs the Dest write base to tile index 0 of the current Dest section.
 *
 * @note Call once per output block, then run the kt_dim steps back to back with
 * @ref _llk_math_matmul_block_ <false>. Any other op that writes the Dest base register
 * (matmul tile, datacopy, eltwise binary, reduce, transpose_dest, SFPU) or a Dest section flip
 * invalidates it, so call this again before the next block.
 */
inline void _llk_math_matmul_set_dest_base_()
{
    _set_dst_write_addr_<DstTileShape::Tile32x32>(0);
}

/**
 * @brief Does matrix multiply operation of Input 0 * Input 1 -> SrcB * SrcA over a block of tiles.
 *
 * Input 0 dim = [rt_dim, 1], Input 1 dim = [1, ct_dim]; output is a matrix block of dimension [rt_dim, ct_dim].
 * For DstSync::SyncHalf: ct_dim * rt_dim <= 8 tiles in a 16-bit format, ct_dim * rt_dim <= 4 tiles in a 32-bit format.
 * For DstSync::SyncFull: ct_dim * rt_dim <= 16 tiles in a 16-bit format, ct_dim * rt_dim <= 8 tiles in a 32-bit format.
 *
 * IMPORTANT NOTES:
 * 1. Dest index always assumed to start at 0 for this operation (see SET_DEST_BASE).
 * 2. If matrix multiplication includes kt_dim > 1 such that matrix multiplication is:
 *    Input 0 [rt_dim, kt_dim] x Input 1 [kt_dim, ct_dim] = Output [rt_dim, ct_dim],
 *    be aware that this function does not iterate over kt_dim; iterate over kt_dim externally to this function.
 *
 * @tparam SET_DEST_BASE: If true, programs the Dest write base to tile 0 on every call. If false, the block
 * uses the Dest base last written.
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 * @param tile_group: Streamed tiles per bank (1, 2, or 4); must match math and unpack init
 * @note Call @ref _llk_math_matmul_init_ with matching template args before this function.
 * @note With SET_DEST_BASE = false, call @ref _llk_math_matmul_set_dest_base_ once per output block, then run
 * the kt_dim steps back to back with no other Dest-writing op in between.
 */
template <bool SET_DEST_BASE = true>
inline void _llk_math_matmul_block_(std::uint8_t ct_dim, std::uint8_t rt_dim, const std::uint8_t tile_group = 1)
{
    // Tile index zero has the same address for every destination shape. A caller that loops over
    // kt_dim may pass SET_DEST_BASE = false after programming the base once per output block
    // (call _llk_math_matmul_set_dest_base_), saving a config write per kt step.
    if constexpr (SET_DEST_BASE)
    {
        _set_dst_write_addr_<DstTileShape::Tile32x32>(0);
    }

    const bool reuse_a                    = ct_dim >= rt_dim;
    const std::uint32_t t_dim             = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t rut_dim           = reuse_a ? ct_dim : rt_dim; // reuse-dim
    const bool strided_dest               = !reuse_a && ct_dim >= 2;
    const std::uint32_t dst_rows_per_tile = strided_dest ? 1U << ckernel::trisc::dest_tile_shape_idx : 0;

    // The reused operand is cleared once per reuse row. Peel the last tile of each row so the
    // steady-state loop is just the MOP launch (no per-tile compare/branch between MOPs).
    // tile_group is 1, 2 or 4: shift instead of a software divide (RV32 has no hardware divider).
    LLK_ASSERT(
        tile_group == 1 || ((tile_group == 2 || tile_group == 4) && rut_dim >= tile_group && (rut_dim & (tile_group - 1)) == 0),
        "matmul block tile_group must be 1, or 2/4 dividing the streamed dimension");
    const std::uint32_t rut_groups = (tile_group == 1) ? rut_dim : ((tile_group == 2) ? (rut_dim >> 1) : (rut_dim >> 2));
    const std::uint32_t rut_body   = rut_groups - 1;
    for (std::uint32_t t = 0; t < t_dim; t++)
    {
        for (std::uint32_t rut = 0; rut < rut_body; rut++)
        {
            ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        }
        ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        if (t + 1 < t_dim)
        {
            if (strided_dest)
            {
                // Dest tile indices have a ct_dim stride (e.g. rt=4,ct=2 -> 0,2,4,6, 1,3,5,7); each subsequence
                // starts one tile * (t+1) further, so the Dest counter is offset explicitly after the clear.
                TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_AB_F);
                TT_SETRWC(p_setrwc::CLR_NONE, 0, dst_rows_per_tile * (t + 1), p_setrwc::SET_D);
            }
            else
            {
                // t_dim > 1 without a strided Dest implies reuse_a. Dest keeps advancing contiguously;
                // only the reused source needs clearing.
                TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_AB_F);
            }
        }
        else
        {
            // Last row: fold the final A/B/D counter reset into the clearing SETRWC.
            if (reuse_a)
            {
                TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_ABD_F);
            }
            else
            {
                TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_ABD_F);
            }
        }
    }
}
