// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "experimental/llk_custom_mm_common.h"
#include "llk_assert.h"
#include "sfpu/experimental/ckernel_wh_replay.h"

using namespace ckernel;
using namespace ckernel::math;

// CUSTOM_MM, Wormhole B0 port of the Blackhole math (same API).
// in0 tile shape: [{1, 2, 4, 8}, 32]; in1 tile shape: [32, 32] (the narrow [32, 16] in1 is Blackhole-only)
// rt_dim: 1; ct_dim: 1 to 34, as long as the output tiles fit in DEST; kt_dim: 1 to 256.
// fidelity: LoFi; HiFi2 / HiFi3 / HiFi4 with ct_dim 1 (each phase's 4 MVMULs, then back to the tile's start with the
// next fidelity phase -- a fourth address mod, which with ct_dim 1 takes the next-tile slot).
//
// Differences from Blackhole:
//   - The Wormhole unpack (_llk_unpack_AB_custom_mm_) lands in0's second face at SrcB row 8 for an 8-row tile (16 for
//     shorter ones, as Blackhole), so the second k-face of in0 is that many rows on.
//   - No split accumulators: every MVMUL accumulates straight onto its output face (as the Wormhole sdpa_custom_mm).
//     The SplitAcc layouts place tiles as their plain layouts, and finalize is a no-op.
//   - Each output face is 8 DEST rows written by one MVMUL; only the first face_r_dim of them are the output.

/**
 * @brief Whether ct_dim output tiles from dst_index fit in the DEST sync region.
 *
 * @tparam Dst: DEST sync mode the kernel runs with, values = <SyncHalf/SyncFull>
 * @tparam layout: DEST layout of the output tiles; dst_index counts tiles of its custom_mm_tile_rows.
 * @param dst_index: First DEST tile index, as passed to @ref _llk_math_custom_mm_.
 * @param ct_dim: Number of output column tiles.
 */
template <DstSync Dst, CustomMmDestLayout layout>
inline bool custom_mm_fits_dest(const std::uint32_t dst_index, const std::uint32_t ct_dim)
{
    constexpr std::uint32_t unit_rows = 16; // DstTileShape::Tile16x16
    return (dst_index + ct_dim) * custom_mm_tile_rows(layout) <= get_dest_max_tiles_rt<Dst, DstTileShape::Tile16x16>() * unit_rows;
}

template <bool transpose, CustomMmDestLayout layout>
inline void custom_mm_wh_configure_addrmod(const std::uint32_t operandB_face_r_dim)
{
    // Output face 1 sits 16 rows on (8 in Compact); tiles are custom_mm_tile_rows(layout) apart.
    constexpr std::uint8_t face_rows             = layout == CustomMmDestLayout::Compact ? 8 : 16;
    constexpr std::uint8_t ADDR_MOD_0_SRCA_INCR  = transpose ? 32 : 16;
    constexpr std::uint8_t ADDR_MOD_1_SRCA_INCR  = transpose ? (64 - 16) : 16;
    constexpr std::uint16_t ADDR_MOD_1_DEST_INCR = 1024 - face_rows;
    constexpr std::uint8_t ADDR_MOD_2_DEST_INCR  = custom_mm_tile_rows(layout);

    addr_mod_t {
        .srca = {.incr = ADDR_MOD_0_SRCA_INCR, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = face_rows, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0); // next in1 face along the width (face 2 if transpose), output face 1

    addr_mod_t {
        .srca = {.incr = ADDR_MOD_1_SRCA_INCR, .clr = 0, .cr = 0},
        .srcb = {.incr = static_cast<std::uint8_t>(operandB_face_r_dim < 8 ? 16 : operandB_face_r_dim), .clr = 0, .cr = 0},
        .dest = {.incr = ADDR_MOD_1_DEST_INCR, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_1); // next k-face: in1 face 2 (1 if transpose), in0 face 1 (face_r_dim rows on), output face 0

    addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = ADDR_MOD_2_DEST_INCR, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_2); // next output tile

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 1, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3); // next k-tile: back to the first output tile (and the first fidelity phase)
}

// High fidelity (ct_dim 1): ADDR_MOD_2 instead ends a fidelity phase -- back to the tile's start in SrcA, SrcB and DEST,
// next phase.
inline void custom_mm_wh_configure_phase_addrmod()
{
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(ADDR_MOD_2);
}

inline void custom_mm_wh_configure_mop(const std::uint32_t ct_dim, const std::uint32_t fidelity_phases = 1)
{
    constexpr std::uint32_t replay_buf_len = 3;
    load_replay_buf(
        ckernel::math::replay_buf_offset,
        replay_buf_len,
        []
        {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_0, 0 /*dst*/); // in0 F0 @ in1 F0 => out F0
            TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_1, 0 /*dst*/); // in0 F0 @ in1 F1 => out F1
            TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_0, 0 /*dst*/); // in0 F1 @ in1 F2 => out F0
        });

    // The 4th MVMUL (in0 F1 @ in1 F3 => out F1) ends a tile (clear SrcA, SrcB is reused by the next output column)
    // or the k-tile (clear both, back to the first output tile).
    const std::uint32_t mvmul_base      = lltt::replay_insn(ckernel::math::replay_buf_offset + 0, replay_buf_len);
    // high fidelity: a phase ends keeping SrcA and SrcB (the next phase multiplies them again)
    const std::uint32_t mvmul_end_tile  = TT_OP_MVMUL(fidelity_phases > 1 ? p_setrwc::CLR_NONE : p_setrwc::CLR_A, 0 /*instr_mod19*/, ADDR_MOD_2, 0 /*dst*/);
    const std::uint32_t mvmul_end_block = TT_OP_MVMUL(p_setrwc::CLR_AB, 0 /*instr_mod19*/, ADDR_MOD_3, 0 /*dst*/);

    // High fidelity (ct_dim 1): the inner loop runs the fidelity phases, each ending with ADDR_MOD_2's phase step.
    ckernel_template tmp = ckernel_template(1 /*outer_loop_len*/, fidelity_phases > 1 ? fidelity_phases : ct_dim, mvmul_base, mvmul_end_tile);
    tmp.set_last_inner_loop_instr(mvmul_end_block);
    tmp.set_last_outer_loop_instr(mvmul_end_block);

    tmp.program();
}

/**
 * @brief Configure the math thread for custom_mm (Wormhole): programs address mods and the MVMUL MOP.
 *
 * @tparam transpose: Transpose in1 faces during the multiply.
 * @tparam layout: DEST layout of the output tiles; pack with the same layout through @ref _llk_pack_custom_mm_init_.
 * @tparam math_fidelity: LoFi, or a higher fidelity with ct_dim 1.
 * @param operandB_face_r_dim: Face row count of in0 (SrcB), one of {1, 2, 4, 8}.
 * @param ct_dim: Number of output column tiles, 1 to 34.
 * @param in1_num_faces: Faces in an in1 tile; 4 on Wormhole.
 * @note Re-run this init after any math op that leaves the Src zero flag at keep (a copy init does).
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_custom_mm_init_.
 */
template <bool transpose = false, CustomMmDestLayout layout = CustomMmDestLayout::Default, MathFidelity math_fidelity = MathFidelity::LoFi>
inline void _llk_math_custom_mm_init_(
    const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim = 1, const std::uint32_t in1_num_faces = TILE_NUM_FACES)
{
    LLK_ASSERT(ct_dim >= 1 && ct_dim <= CUSTOM_MM_MAX_CT_DIM, "custom_mm: ct_dim must be 1 to 34");
    LLK_ASSERT(in1_num_faces == TILE_NUM_FACES, "custom_mm (Wormhole): in1 must be a [32, 32] tile");
    LLK_ASSERT(
        operandB_face_r_dim == 1 || operandB_face_r_dim == 2 || operandB_face_r_dim == 4 || operandB_face_r_dim == 8,
        "custom_mm: in0 face_r_dim must be 1, 2, 4 or 8");
    constexpr std::uint32_t phases = is_high_fidelity(math_fidelity) ? to_underlying(math_fidelity) : 1;
    LLK_ASSERT(phases == 1 || ct_dim == 1, "custom_mm (Wormhole): high fidelity needs ct_dim 1");
    custom_mm_wh_configure_addrmod<transpose, layout>(operandB_face_r_dim);
    if constexpr (phases > 1)
    {
        custom_mm_wh_configure_phase_addrmod();
    }
    custom_mm_wh_configure_mop(ct_dim, phases);

    math::reset_counters(p_setrwc::SET_ABD_F);

    // A preceding datacopy leaves the Src zero flag at keep; MVMUL needs the operand-driven value.
    math::_configure_default_zero_flag_state_();
}

/**
 * @brief Run the custom_mm MVMUL MOP over kt_dim k-tiles into DEST (Wormhole).
 *
 * @tparam layout: Must match the init.
 * @tparam finalize: Accepted for API parity with Blackhole; Wormhole keeps no split partials, so it is a no-op.
 * @param operandB_face_r_dim: Face row count of in0 (SrcB); must match the init.
 * @param dst_index: First DEST output tile, counted in custom_mm_tile_rows of the layout.
 * @param kt_dim: Number of k-tiles to accumulate, 1 to 256.
 * @param ct_dim: Number of output column tiles; must match the init.
 * @param in1_num_faces: Faces in an in1 tile; must match the init.
 * @note Call @ref _llk_math_custom_mm_init_ first. On the unpack thread, pair with @ref _llk_unpack_AB_custom_mm_.
 */
template <CustomMmDestLayout layout = CustomMmDestLayout::Default, bool finalize = custom_mm_split_acc(layout)>
inline void _llk_math_custom_mm_(
    [[maybe_unused]] const std::uint32_t operandB_face_r_dim,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    [[maybe_unused]] const std::uint32_t ct_dim        = 1,
    [[maybe_unused]] const std::uint32_t in1_num_faces = TILE_NUM_FACES)
{
    LLK_ASSERT(kt_dim >= 1 && kt_dim <= CUSTOM_MM_MAX_KT_DIM, "custom_mm: kt_dim must be 1 to 256");
    static_assert(!finalize || custom_mm_split_acc(layout), "custom_mm: finalize merges split partials, so it needs a SplitAcc layout");
    constexpr std::uint32_t tile_rows     = custom_mm_tile_rows(layout);
    constexpr DstTileShape dst_tile_shape = tile_rows == 16 ? DstTileShape::Tile16x16 : (tile_rows == 32 ? DstTileShape::Tile32x16 : DstTileShape::Tile32x32);
    math::set_dst_write_addr<dst_tile_shape, UnpackDestination::SrcRegs>(dst_index);

    for (std::uint32_t i = 0; i < kt_dim; i++)
    {
        TTI_MOP(1 /*mop_type*/, 0 /*loop_count*/, 0 /*zmask_lo16*/);
    }
}
