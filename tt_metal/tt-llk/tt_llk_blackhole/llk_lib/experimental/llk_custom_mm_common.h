// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "tensor_shape.h"

namespace ckernel
{

/**
 * Where custom_mm puts its [{1, 2, 4, 8}, 32] output tiles in DEST. Each tile has two output faces of up to 8 rows;
 * narrow in1 tiles (see custom_mm_narrow) fill only face 0.
 *
 *   Default          tiles 64 rows apart, output face 1 at row 16
 *   DefaultSplitAcc  as Default, accumulating the second k-face's partials at rows 8 and 24 for finalize to merge
 *   Dense            tiles 32 rows apart, output face 1 at row 16
 *   DenseSplitAcc    as Dense, with the split partials at rows 8 and 24
 *   Compact          tiles 16 rows apart, output face 1 at row 8, no room for split partials
 *
 * Init and execute must use the same layout, on the math and pack threads alike.
 *
 * The tile spacing sets how many output tiles, and so how wide a ct_dim, fit in DEST: 8 Default, 16 Dense or 32
 * Compact tiles in a 16-bit SyncHalf DEST (512 rows), twice that with SyncFull and half that with a 32-bit DEST.
 * See custom_mm_fits_dest.
 */
enum class CustomMmDestLayout : std::uint8_t
{
    Default,
    DefaultSplitAcc,
    Dense,
    DenseSplitAcc,
    Compact,
};

// DEST rows from one output tile to the next; dst_index counts tiles of this many rows.
constexpr std::uint32_t custom_mm_tile_rows(const CustomMmDestLayout layout)
{
    switch (layout)
    {
        case CustomMmDestLayout::Dense:
        case CustomMmDestLayout::DenseSplitAcc:
            return 32;
        case CustomMmDestLayout::Compact:
            return 16;
        default:
            return 64;
    }
}

constexpr bool custom_mm_split_acc(const CustomMmDestLayout layout)
{
    return layout == CustomMmDestLayout::DefaultSplitAcc || layout == CustomMmDestLayout::DenseSplitAcc;
}

// Phase-1 DEST row offset for DenseSplitAcc HiFi2 in a 16-bit DEST bank (512 rows = 16 Dense tiles). When at most 8
// Dense tiles occupy the lower half of the bank (rows 0..255), rows 256..511 are free scratch space for fidelity
// phase 1, avoiding the 5-cycle DEST block-read scoreboard stall between phases.
// Opt-in (hifi2_dest_scratch of the math init and call): the caller reserves rows 256..256 + ct_dim*32 - 1 of the
// acquired DEST bank for the matmul (no live data there during a finalizing call; dead data is fine, as the call clears
// those faces with ZEROACC before its first MVMUL and again after its finalize).
constexpr std::uint32_t CUSTOM_MM_HIFI2_DENSE_SCRATCH_OFFSET    = 256;
constexpr std::uint32_t CUSTOM_MM_HIFI2_DENSE_SCRATCH_MAX_TILES = CUSTOM_MM_HIFI2_DENSE_SCRATCH_OFFSET / custom_mm_tile_rows(CustomMmDestLayout::DenseSplitAcc);

// Whether an opted-in (hifi2_dest_scratch) DenseSplitAcc HiFi2 init separates its fidelity phase-1 partials into the
// upper half of the 16-bit DEST bank (+256 rows from each output tile). Evaluated once per init or call, never per tile.
constexpr bool custom_mm_hifi2_dense_phase1_scratch(const CustomMmDestLayout layout, const std::uint32_t ct_dim)
{
    return layout == CustomMmDestLayout::DenseSplitAcc && ct_dim >= 2 && ct_dim <= CUSTOM_MM_HIFI2_DENSE_SCRATCH_MAX_TILES;
}

// MVMULs of one output tile per fidelity phase (2 output faces x 2 k-faces), and of both HiFi2 phases.
constexpr std::uint32_t CUSTOM_MM_MVMULS_PER_PHASE = 4;
constexpr std::uint32_t CUSTOM_MM_HIFI2_NUM_MVMULS = 2 * CUSTOM_MM_MVMULS_PER_PHASE;

// Phase-1 DEST row offset for DefaultSplitAcc HiFi2: each 64-row tile has unused rows +32..+63. Kept for in0 faces
// under 8 rows with ct_dim >= 2 (8-row in0 faces and ct_dim == 1 regress on the unpack/math handoff and keep shared
// rows). Evaluated once per init or call, never per tile.
// Contract: phase 1 then owns the whole 64-row slot of each output tile. Rows +32..+63 carry the phase-1 partials from
// the first call of a chain to its finalize and are not cleared (before or after), so like the output rows they must
// be zero at the start of the chain: no dead data in faces 2 and 3 of the slot either (e.g. a 4-face copy left
// earlier in the acquire), as the finalize would fold it into the output.
constexpr std::uint32_t CUSTOM_MM_HIFI2_DEFAULT_PHASE1_OFFSET = 32;

constexpr bool custom_mm_hifi2_phase1_rows(const CustomMmDestLayout layout, const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim)
{
    return layout == CustomMmDestLayout::DefaultSplitAcc && operandB_face_r_dim != 8 && ct_dim >= 2;
}

constexpr std::uint32_t custom_mm_hifi2_phase1_offset(const CustomMmDestLayout layout)
{
    return layout == CustomMmDestLayout::DenseSplitAcc ? CUSTOM_MM_HIFI2_DENSE_SCRATCH_OFFSET : CUSTOM_MM_HIFI2_DEFAULT_PHASE1_OFFSET;
}

// Faces in a narrow in1 tile: [32, 16], or [16, 32] with transpose. A full in1 tile has MAX_NUM_FACES.
constexpr std::uint32_t CUSTOM_MM_NARROW_IN1_NUM_FACES = MAX_NUM_FACES / 2;

// Whether in1 is a 2-face [32, 16] tile ([16, 32] with transpose); both keep their faces in k order.
constexpr bool custom_mm_narrow(const std::uint32_t in1_num_faces)
{
    return in1_num_faces == CUSTOM_MM_NARROW_IN1_NUM_FACES;
}

// Whether the init and execute can take this in1 face count.
constexpr bool custom_mm_legal_in1_num_faces(const std::uint32_t in1_num_faces)
{
    return in1_num_faces == CUSTOM_MM_NARROW_IN1_NUM_FACES || in1_num_faces == MAX_NUM_FACES;
}

// Whether in1 is a full [32, 32] tile, or a narrow one with both faces along k: [32, 16], or [16, 32] with transpose.
// Checks the shape, since a wrongly oriented or short-faced 2-face tile has the same face count.
template <bool transpose>
constexpr bool custom_mm_legal_in1_shape(const TensorShape shape)
{
    const bool full   = shape.num_faces_r_dim == 2 && shape.num_faces_c_dim == 2;
    const bool narrow = transpose ? (shape.num_faces_r_dim == 1 && shape.num_faces_c_dim == 2) : (shape.num_faces_r_dim == 2 && shape.num_faces_c_dim == 1);
    return shape.face_r_dim == MAX_FACE_R_DIM && shape.face_c_dim == MAX_FACE_C_DIM && (full || narrow);
}

// Instructions in the HiFi2 separate-rows finalize of one output face: per group of 4 in0 rows a MOVD2B of the phase-0
// split partial, a MOVD2A of the phase-1 main partial and a MOVD2B of the phase-1 split partial, plus the ELWADD that
// sums the first two onto the phase-0 main partial and the ZEROSRC of SrcA.
constexpr std::uint32_t custom_mm_hifi2_face_finalize_len(const std::uint32_t operandB_face_r_dim)
{
    return (operandB_face_r_dim == 8 ? 2 : 1) * 3 + 2;
}

// Math replay length of one output tile (MOVD2Bs doubled for 8-row in0 faces):
// full: 4 MVMUL + 2 MOVD2B + ZEROSRC + 2 ELWADD = 9 (11); narrow: 2 MVMUL + 1 MOVD2B + ZEROSRC + 1 ELWADD = 5 (6).
// HiFi2 (full in1 only) records the 4 MVMULs once per fidelity phase: 13 (15). With phase1_rows (separate phase-1
// rows: custom_mm_hifi2_dense_phase1_scratch with the hifi2_dest_scratch opt-in, or custom_mm_hifi2_phase1_rows) it
// records the 8 MVMULs and then the finalize of one output face, which the call replays once per face
// (custom_mm_hifi2_face_finalize_len): 13 (16).
// Keep in sync with the replay recordings in llk_math_custom_mm.h.
constexpr std::uint32_t custom_mm_replay_buf_len(
    const std::uint32_t operandB_face_r_dim, const std::uint32_t in1_num_faces, const bool hifi2 = false, const bool phase1_rows = false)
{
    if (custom_mm_narrow(in1_num_faces))
    {
        return operandB_face_r_dim == 8 ? 6 : 5;
    }
    if (hifi2 && phase1_rows)
    {
        return CUSTOM_MM_HIFI2_NUM_MVMULS + custom_mm_hifi2_face_finalize_len(operandB_face_r_dim);
    }
    return (operandB_face_r_dim == 8 ? 11 : 9) + (hifi2 ? CUSTOM_MM_HIFI2_NUM_MVMULS - CUSTOM_MM_MVMULS_PER_PHASE : 0);
}

// Longest math replay program an init of this fidelity records: full in1 with 8-row in0 faces, LoFi 11 and HiFi2 16
// (with phase1_rows; 15 without).
constexpr std::uint32_t custom_mm_max_replay_buf_len(const bool hifi2)
{
    const std::uint32_t full_in1 = custom_mm_replay_buf_len(8, MAX_NUM_FACES, hifi2);
    const std::uint32_t rows     = custom_mm_replay_buf_len(8, MAX_NUM_FACES, hifi2, hifi2);
    return full_in1 > rows ? full_in1 : rows;
}

// Widest ct_dim the unpack MOP covers: the full unpack and 8 reuses, two more runs of 8 reuses, then 9 reuses ending
// in the final one. DEST capacity usually bounds it first.
constexpr std::uint32_t CUSTOM_MM_MAX_CT_DIM = 34;

} // namespace ckernel
