// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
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
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_math_common.h"

using namespace ckernel;
using namespace ckernel::math;

namespace hal_lib
{

template <hal::AddressModifier AddrMode, hal::fpu::SourceRelease Release = hal::fpu::SourceRelease::None>
inline constexpr std::uint32_t custom_mm_mvmul_op =
    hal::fpu::MatrixUnit.operation().matmul<hal::fpu::Matmul {.address_modifier = AddrMode, .release = Release}>();

template <hal::AddressModifier AddrMode, hal::fpu::SourceRelease Release = hal::fpu::SourceRelease::None>
inline __attribute__((always_inline)) void custom_mm_mvmul()
{
    hal::fpu::MatrixUnit.matmul<hal::fpu::Matmul {.address_modifier = AddrMode, .release = Release}>();
}

template <hal::AddressModifier AddrMode, hal::fpu::SourceRelease Release>
inline __attribute__((always_inline)) void custom_mm_elwadd_acc()
{
    constexpr hal::fpu::Eltwise op {
        .operation        = hal::fpu::EltwiseOperation::Add,
        .broadcast        = hal::fpu::SrcBBroadcast::None,
        .dest_write       = hal::fpu::DestWriteMode::Accumulate,
        .address_modifier = AddrMode,
        .release          = Release};
    hal::fpu::MatrixUnit.eltwise<op>();
}

// Split partials (Dest rows 8..15 of faces 0 and 1) into the lower half of SrcB for finalization, four rows per move.
inline constexpr hal::move::Transfer<hal::move::Dst, hal::move::SrcB> custom_mm_f0_split_partial_to_srcb {
    .from_row = 0 + 8, .to_row = 32, .number_of_rows = hal::move::rows::Four, .address_modifier = hal::AddressModifier::AddrMod5};
inline constexpr hal::move::Transfer<hal::move::Dst, hal::move::SrcB> custom_mm_f1_split_partial_to_srcb {
    .from_row = 16 + 8, .to_row = 16, .number_of_rows = hal::move::rows::Four, .address_modifier = hal::AddressModifier::AddrMod7};
// The lower four rows of each split partial, for 8-row faces.
inline constexpr hal::move::Transfer<hal::move::Dst, hal::move::SrcB> custom_mm_f0_split_partial_lower_to_srcb {
    .from_row = 0 + 8 + 4, .to_row = 0 + 4, .number_of_rows = hal::move::rows::Four, .address_modifier = hal::AddressModifier::AddrMod7};
inline constexpr hal::move::Transfer<hal::move::Dst, hal::move::SrcB> custom_mm_f1_split_partial_lower_to_srcb {
    .from_row = 16 + 8 + 4, .to_row = 16 + 4, .number_of_rows = hal::move::rows::Four, .address_modifier = hal::AddressModifier::AddrMod7};

// Zero the math-side current SrcA bank.
inline __attribute__((always_inline)) void custom_mm_zero_srca()
{
    constexpr hal::Operation op = hal::tensix_registers::SrcA.operation().zero_out();
    hal::run(op);
}

} // namespace hal_lib

// CUSTOM_MM
// Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
// in0 tile shape: [{1, 2, 4, 8}, 32]
// in1 tile shape: [32, 32] or [32, 16] ([16, 32] with transpose), giving [{1, 2, 4, 8}, 32] or [{1, 2, 4, 8}, 16] output tiles
// rt_dim: 1
// ct_dim: any integer from 1 to 34, as long as the ct_dim output tiles fit in the DEST sync region
//         (custom_mm_tile_rows of the CustomMmDestLayout each)
// kt_dim: any integer of 1 or more
// fidelity: LoFi, or HiFi2 with [32, 32] in1 and a SplitAcc layout. HiFi2 runs the four MVMULs of each output tile a
//           second time at fidelity phase 1, which multiplies the next 5 mantissa bits of in1 (SrcA) by the same in0
//           (SrcB) bits into the same DEST rows, so a 7-bit block float in1 is multiplied whole. SrcA and SrcB are not
//           unpacked again; only the multiplies repeat. 16-bit DEST DenseSplitAcc HiFi2 can opt in to running phase 1
//           on upper-half scratch rows (hifi2_dest_scratch), which the caller then reserves.
// throttle: not supported

/**
 * @brief Whether ct_dim output tiles from dst_index fit in the DEST sync region.
 *
 * @tparam Dst: DEST sync mode the kernel runs with, values = <SyncHalf/SyncFull>
 * @tparam layout: DEST layout of the output tiles; dst_index counts tiles of its custom_mm_tile_rows.
 * @param dst_index: First DEST tile index, as passed to @ref _llk_math_custom_mm_.
 * @param ct_dim: Number of output column tiles.
 * @note For LLK asserts: reads the DEST accumulation mode from config.
 */
template <DstSync Dst, CustomMmDestLayout layout>
inline bool custom_mm_fits_dest(const std::uint32_t dst_index, const std::uint32_t ct_dim)
{
    constexpr std::uint32_t unit_rows = 16; // DstTileShape::Tile16x16
    return (dst_index + ct_dim) * custom_mm_tile_rows(layout) <= get_dest_max_tiles_rt<Dst, DstTileShape::Tile16x16>() * unit_rows;
}

template <bool transpose, CustomMmDestLayout layout>
inline void custom_mm_configure_addrmod()
{
    constexpr bool split_acc = custom_mm_split_acc(layout);
    constexpr bool compact   = layout == CustomMmDestLayout::Compact;

    constexpr std::uint8_t ADDR_MOD_0_SRCA_INCR  = transpose ? 32 : 16;
    constexpr std::uint8_t ADDR_MOD_0_DEST_INCR  = compact ? 8 : 16;
    constexpr std::uint8_t ADDR_MOD_1_SRCA_INCR  = transpose ? (64 - 16) : 16;
    constexpr std::uint16_t ADDR_MOD_1_DEST_INCR = (split_acc || compact) ? (1024 - 8) : (1024 - 16);
    constexpr std::uint8_t ADDR_MOD_2_DEST_INCR  = custom_mm_tile_rows(layout);

    namespace addr_mod = hal_lib::addr_mod;

    // Move to the next face in width dimension, if transpose that is face 2 instead of face 1,
    // if Compact output face 1 starts at row 8 instead of 16
    constexpr addr_mod::Math next_width_face {.srca = {.incr = ADDR_MOD_0_SRCA_INCR}, .dest = {.incr = ADDR_MOD_0_DEST_INCR}};
    addr_mod::set<hal::AddressModifier::AddrMod0, next_width_face>();
    // Move to the next face in inner dimension, if transpose that is face 1 instead of face 2,
    // if split_acc next inner dim is stored at rows 8 and 24 instead of 0 and 16
    constexpr addr_mod::Math next_inner_face {.srca = {.incr = ADDR_MOD_1_SRCA_INCR}, .srcb = {.incr = 16}, .dest = {.incr = ADDR_MOD_1_DEST_INCR}};
    addr_mod::set<hal::AddressModifier::AddrMod1, next_inner_face>();
    // Move to the next tile in width dimension, custom_mm_tile_rows down
    constexpr addr_mod::Math next_width_tile {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = ADDR_MOD_2_DEST_INCR, .cr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod2, next_width_tile>();
    // Move to the next inner dimension, resets everything
    constexpr addr_mod::Math next_inner_dim {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod3, next_inner_dim>();
    // Last MVMUL if finalization enabled, resets SrcA and SrcB, moves Dest to the beginning of the just multiplied tile
    constexpr addr_mod::Math finalize_rewind_dest {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.cr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod4, finalize_rewind_dest>();
    // Move SrcB to 32 in preparation for finalization ELWADD
    constexpr addr_mod::Math srcb_to_finalize_rows {.srcb = {.incr = 32}};
    addr_mod::set<hal::AddressModifier::AddrMod5, srcb_to_finalize_rows>();
}

// Narrow in1: each MVMUL steps to the next k-face in SrcA and SrcB, accumulating onto the same output rows (+8 if
// split_acc). Run after custom_mm_configure_addrmod; overrides its ADDR_MOD_0 and leaves ADDR_MOD_1 and 6 unused.
template <CustomMmDestLayout layout>
inline void custom_mm_configure_narrow_addrmod()
{
    constexpr std::uint8_t ADDR_MOD_0_DEST_INCR = custom_mm_split_acc(layout) ? 8 : 0;

    // Move to the next face in inner dimension, F1 of in1 with or without transpose
    constexpr hal_lib::addr_mod::Math next_inner_face {.srca = {.incr = 16}, .srcb = {.incr = 16}, .dest = {.incr = ADDR_MOD_0_DEST_INCR}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_inner_face>();
}

inline void custom_mm_configure_narrow_mop(const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim)
{
    hal::replay::record(
        hal::replay::BufferRange {ckernel::math::replay_buf_offset, custom_mm_replay_buf_len(operandB_face_r_dim, CUSTOM_MM_NARROW_IN1_NUM_FACES)},
        [operandB_face_r_dim]
        {
            hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod0>(); // F0 @ F0 => 0

            // Finalization phase, as in custom_mm_configure_mop but with a single output face
            hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod4>(); // F1 @ F1 => 0 (8 if split_acc)

            // Move the 4 rows of the split partial to rows 32+ of SrcB for finalization
            hal::fpu::MatrixUnit.transfer<hal_lib::custom_mm_f0_split_partial_to_srcb>();

            // Move lower 4 rows if they exist (SrcB is now at row 32)
            if (operandB_face_r_dim == 8)
            {
                hal::fpu::MatrixUnit.transfer<hal_lib::custom_mm_f0_split_partial_lower_to_srcb>();
            }

            // Zero SrcA as it is not reused and we need to add zero to the split partial in SrcB
            hal_lib::custom_mm_zero_srca();

            // Partial in dest + split partial in SrcB (row 32) => final output face in dest (clear only SrcA as B is reused)
            hal_lib::custom_mm_elwadd_acc<hal::AddressModifier::AddrMod2, hal::fpu::SourceRelease::SrcA>();
        });

    // The single top MVMUL from the replay buffer, then the end of tile or block MVMULs as in custom_mm_configure_mop
    constexpr std::uint32_t mvmul_base      = hal::replay::get_operation<hal::replay::BufferRange {ckernel::math::replay_buf_offset + 0, 1 /*count*/}>();
    constexpr std::uint32_t mvmul_end_tile  = hal_lib::custom_mm_mvmul_op<hal::AddressModifier::AddrMod2, hal::fpu::SourceRelease::SrcA>;
    constexpr std::uint32_t mvmul_end_block = hal_lib::custom_mm_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::Both>;

    // last_inner is not patched: with an outer count of 1 the expander never issues it.
    hal::mop::program(hal::mop::loop(1 /*outer*/, hal::mop::loop(ct_dim, mvmul_base, mvmul_end_tile)).patch(hal::mop::last_outer, mvmul_end_block));
}

template <bool split_acc>
inline void custom_mm_configure_mop(const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim)
{
    hal::replay::record(
        hal::replay::BufferRange {ckernel::math::replay_buf_offset, custom_mm_replay_buf_len(operandB_face_r_dim, TILE_NUM_FACES)},
        [operandB_face_r_dim]
        {
            hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod0>(); // F0 @ F0 => 0
            hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod1>(); // F0 @ F1 (F2 if transpose) => 16
            hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod0>(); // F1 @ F2 (F1 if transpose) => 0 (8 if split_acc)

            // Finalization phase
            hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod4>(); // F1 @ F3 => 16 (24 if split_acc) (clear none,
                                                                        // as both SrcA and SrcB banks are required for finalization)

            // We will exploit AddDst for finalization to calculate:
            // Dst = partial (in dest) + (split partial (moved to SrcB) + 0 (zeroed SrcA))
            // This way we avoid additional set of moves and move only one set of partials to SrcB
            // We have to move them to SrcB as we have to zero out the other Src register
            // and that can only be SrcA as it is not reused
            // Since we are going to keep reusing SrcB,
            // we have to move partials in lower half of SrcB as upper half contains inputs that are being reused

            // Move the 4 rows of the F0 split partial to rows 32+ of SrcB for finalization
            hal::fpu::MatrixUnit.transfer<hal_lib::custom_mm_f0_split_partial_to_srcb>();
            // Move the 4 rows of the F1 split partial to rows 48+ of SrcB for finalization
            hal::fpu::MatrixUnit.transfer<hal_lib::custom_mm_f1_split_partial_to_srcb>();

            // Move lower 4 rows if they exist
            if (operandB_face_r_dim == 8)
            {
                hal::fpu::MatrixUnit.transfer<hal_lib::custom_mm_f0_split_partial_lower_to_srcb>();
                hal::fpu::MatrixUnit.transfer<hal_lib::custom_mm_f1_split_partial_lower_to_srcb>();
            }

            // Zero SrcA as it is not reused and we need to add zero to split partials in SrcB
            hal_lib::custom_mm_zero_srca();

            // F0 partial in dest + F0 split partial in SrcB (row 32) => final F0 in dest
            hal_lib::custom_mm_elwadd_acc<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::None>();
            // F1 partial in dest + F1 split partial in SrcB (row 48) => final F1 in dest (clear only SrcA as B is reused)
            hal_lib::custom_mm_elwadd_acc<hal::AddressModifier::AddrMod2, hal::fpu::SourceRelease::SrcA>();
        });

    // Top 3 MVMUL instructions from the replay buffer
    constexpr std::uint32_t mvmul_base = hal::replay::get_operation<hal::replay::BufferRange {ckernel::math::replay_buf_offset + 0, 3 /*count*/}>();
    // F1 @ F3 => 16 (24 if split_acc) (clear only SrcA as SrcB is reused)
    constexpr std::uint32_t mvmul_end_tile = hal_lib::custom_mm_mvmul_op<hal::AddressModifier::AddrMod2, hal::fpu::SourceRelease::SrcA>;
    // F1 @ F3 => 16 (24 if split_acc) (clear both SrcA and SrcB as this is the end if the block)
    constexpr std::uint32_t mvmul_end_block = hal_lib::custom_mm_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::Both>;

    // Mop runs a single inner dim, perform ct_dim tile multiplications while reusing a single SrcB bank
    // For all ct_dim iterations except the last we run 4 MVMULs from mvmul_base and mvmul_end_tile
    // (clearing only SrcA and moving to next output tile in Dest)
    // For the last ct_dim iteration we run 4 MVMULs from mvmul_base and mvmul_end_block
    // (clearing both SrcA and SrcB and moving back to the beginning of Dest for next inner dim)

    // last_inner is not patched: with an outer count of 1 the expander never issues it.
    hal::mop::program(hal::mop::loop(1 /*outer*/, hal::mop::loop(ct_dim, mvmul_base, mvmul_end_tile)).patch(hal::mop::last_outer, mvmul_end_block));
}

// The fidelity and hifi2_dest_scratch the last _llk_math_custom_mm_init_ programmed, which every _llk_math_custom_mm_
// must pass. Only written through LLK_ASSERT_BLOCK and read inside LLK_ASSERT (see llk_assert_fp32_dest_acc_en).
#ifdef ENABLE_LLK_ASSERT
inline std::uint32_t llk_assert_custom_mm_math_mode = 0xff;
#else
extern std::uint32_t llk_assert_custom_mm_math_mode;
#endif

constexpr std::uint32_t custom_mm_math_mode(const MathFidelity fidelity, const bool hifi2_dest_scratch)
{
    return static_cast<std::uint32_t>(fidelity) | (hifi2_dest_scratch ? 0x100 : 0);
}

// llk_assert_custom_mm_math_mode once another op's replay load overwrote part of the init's program: the next call
// needs a new init (see llk_math_custom_mm_reuse_dest_srcb.h).
constexpr std::uint32_t CUSTOM_MM_MATH_MODE_REPLAY_OVERWRITTEN = 0x200;

// End of the math replay slots a program of this fidelity may take (its longest one).
constexpr std::uint32_t custom_mm_replay_end(const MathFidelity fidelity)
{
    return ckernel::math::replay_buf_offset + custom_mm_max_replay_buf_len(fidelity == MathFidelity::HiFi2);
}

// The highest custom_mm_replay_end of any program load (an init, or a scratch call's restore of the init's schedule)
// since custom_mm_reuse_dest_srcb last recorded its program at the top of the FPU replay half, so that op can assert
// its program is still loaded. Assert-only, like the mode above.
#ifdef ENABLE_LLK_ASSERT
inline std::uint32_t llk_assert_custom_mm_replay_end = 0;
#else
extern std::uint32_t llk_assert_custom_mm_replay_end;
#endif

// Under LLK asserts: record that a program of this fidelity was just loaded at the window base.
inline void custom_mm_note_replay_load(const MathFidelity fidelity)
{
    const std::uint32_t end         = custom_mm_replay_end(fidelity);
    llk_assert_custom_mm_replay_end = llk_assert_custom_mm_replay_end > end ? llk_assert_custom_mm_replay_end : end;
}

// Compile-time checks shared by the math init and call.
template <CustomMmDestLayout layout, MathFidelity fidelity, bool hifi2_dest_scratch>
constexpr void custom_mm_check_fidelity()
{
    static_assert(fidelity == MathFidelity::LoFi || fidelity == MathFidelity::HiFi2, "custom_mm: only LoFi and HiFi2 are supported");
    static_assert(fidelity == MathFidelity::LoFi || custom_mm_split_acc(layout), "custom_mm: HiFi2 needs a SplitAcc layout");
    static_assert(
        !hifi2_dest_scratch || (fidelity == MathFidelity::HiFi2 && layout == CustomMmDestLayout::DenseSplitAcc),
        "custom_mm: hifi2_dest_scratch needs HiFi2 and DenseSplitAcc");
}

// HiFi2 ADDR_MOD_4, the step from fidelity phase 0 to phase 1: SrcA and SrcB back to the tile start, next phase, and
// DEST back to the tile start or, with phase1_separate, from +24 on to the layout's phase-1 rows (+32 DefaultSplitAcc,
// +256 DenseSplitAcc) with CR left at the tile start. phase1_separate is a runtime value in a kernel (it depends on
// ct_dim, and for DefaultSplitAcc on the in0 face rows), and SETC16 encodes the address mode as an immediate, so each
// branch sets compile-time fields.
template <CustomMmDestLayout layout>
inline void custom_mm_set_hifi2_phase1_addrmod(const bool phase1_separate)
{
    // DEST row of the last phase-0 MVMUL (F1 @ F3): face 1 plus the split accumulator offset.
    constexpr std::uint32_t last_phase0_dest_row = FACE_R_DIM + FACE_R_DIM / 2;
    constexpr std::int16_t p1_incr               = static_cast<std::int16_t>(custom_mm_hifi2_phase1_offset(layout) - last_phase0_dest_row);
    if (phase1_separate)
    {
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 0},
            .srcb     = {.incr = 0, .clr = 1, .cr = 0},
            .dest     = {.incr = p1_incr, .clr = 0, .cr = 0},
            .fidelity = {.incr = 1, .clr = 0},
        }
            .set(ADDR_MOD_4);
    }
    else
    {
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 0},
            .srcb     = {.incr = 0, .clr = 1, .cr = 0},
            .dest     = {.incr = 0, .clr = 0, .cr = 1},
            .fidelity = {.incr = 1, .clr = 0},
        }
            .set(ADDR_MOD_4);
    }
}

// HiFi2: rewrites ADDR_MOD_2 to 5 of custom_mm_configure_addrmod (ADDR_MOD_0, 1, 6 and 7 stay). Compared to LoFi,
// ADDR_MOD_2 and 3 also clear the fidelity phase, 4 steps it (end of phase 0: SrcA and SrcB to 0; DEST back to the
// tile start, or when phase1_separate is enabled on to the layout's phase-1 rows at +32 for DefaultSplitAcc or +256
// for 16-bit DenseSplitAcc while keeping CR at the tile start) and no longer serves the finalize, and 5 (the last
// MVMUL before the finalize adds) also resets SrcA, DEST and the phase. The SrcB counter is 16 there (ADDR_MOD_1
// stepped it in this phase), so a step of 16 leaves it at 32.
template <CustomMmDestLayout layout>
inline void custom_mm_configure_hifi2_addrmod(const bool phase1_separate = false)
{
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = custom_mm_tile_rows(layout), .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_2); // Next tile in the width dimension, back to fidelity phase 0

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 0, .clr = 1, .cr = 0},
        .dest     = {.incr = 0, .clr = 1, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3); // Next inner dimension, resets everything, back to fidelity phase 0

    custom_mm_set_hifi2_phase1_addrmod<layout>(phase1_separate);

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 0},
        .srcb     = {.incr = 16, .clr = 0, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_5); // Last MVMUL before the finalize adds: tile start, phase 0, SrcB counter at 32
}

// Zero the phase-1 scratch faces of the ct_dim DenseSplitAcc tiles from dst_index (FACE_R_DIM rows a face, from row
// 256). The face index is relative to the DEST half that the math DEST offset addresses (hal::ZeroScope::Face), so call
// it only after set_dst_write_addr(dst_index) of this call.
inline void custom_mm_hifi2_clear_scratch(const std::uint32_t dst_index, const std::uint32_t ct_dim)
{
    constexpr std::uint32_t faces_per_tile = custom_mm_tile_rows(CustomMmDestLayout::DenseSplitAcc) / FACE_R_DIM;
    const std::uint32_t scratch_face_base  = CUSTOM_MM_HIFI2_DENSE_SCRATCH_OFFSET / FACE_R_DIM + dst_index * faces_per_tile;
    for (std::uint32_t f = 0; f < ct_dim * faces_per_tile; f++)
    {
        TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, scratch_face_base + f);
    }
}

// HiFi2 MOP: the replay holds both phases' MVMULs (CUSTOM_MM_HIFI2_NUM_MVMULS) and the finalize of
// custom_mm_configure_mop. The first finalize MOVD2B uses the zero-step ADDR_MOD_7, as the last MVMUL (ADDR_MOD_5)
// already moved the SrcB counter to 32.
//
// Separate phase-1 DEST mode (DefaultSplitAcc at +32..+63 via custom_mm_hifi2_phase1_rows, or 16-bit DenseSplitAcc at
// +256..+287 via hifi2_dest_scratch and custom_mm_hifi2_dense_phase1_scratch): phase 1 accumulates on separate DEST
// rows, eliminating the 5-cycle DEST block-read stall between fidelity phases. Per output face, finalize moves the
// phase-0 split partial (+8) to SrcB and the phase-1 main partial (+p1) to SrcA for an ELWADD onto the phase-0 main
// partial, then moves the phase-1 split partial (+p1+8) to SrcB and zeros SrcA for the closing ELWADD issued by the
// call. For DenseSplitAcc, the call clears its upper-half scratch faces with ZEROACC before the first MVMUL and again
// after the finalize (see _llk_math_custom_mm_). Contracts: DenseSplitAcc (the hifi2_dest_scratch opt-in): no live
// caller data occupies rows 256 + dst_index*32 .. 256 + (dst_index + ct_dim)*32 - 1 of the acquired DEST bank during a
// finalizing call; dead data is fine. DefaultSplitAcc: rows +32..+63 of each output tile carry phase-1 partials across
// finalize = false calls and are never cleared, so the whole 64-row slot must be zero at the start of the chain.
template <CustomMmDestLayout layout>
inline void custom_mm_configure_hifi2_mop(const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim, const bool phase1_separate = false)
{
    load_replay_buf(
        ckernel::math::replay_buf_offset,
        custom_mm_replay_buf_len(operandB_face_r_dim, TILE_NUM_FACES, true, phase1_separate),
        [operandB_face_r_dim, phase1_separate]
        {
            // Phase 0: implicit 1 and the top 4 mantissa bits of in1
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // F0 @ F0 => 0
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0); // F0 @ F1 => 16
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // F1 @ F2 => 8
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0); // F1 @ F3 => 24, then phase 1 at tile start (+p1 if phase1_separate)
            // Phase 1: the next 5 mantissa bits of in1, same faces, same DEST rows (+p1 if phase1_separate)
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);

            if (phase1_separate)
            {
                constexpr std::uint32_t p1 = custom_mm_hifi2_phase1_offset(layout);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);        // Last MVMUL, then the finalize of one output face
                TTI_MOVD2B(0, 0, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 8);  // Phase-0 split partial to SrcB rows 32+ of the face
                TTI_MOVD2A(0, 0, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, p1); // Phase-1 main partial to SrcA rows of the face
                if (operandB_face_r_dim == 8)
                {
                    TTI_MOVD2B(0, 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 8 + 4);
                    TTI_MOVD2A(0, 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, p1 + 4);
                }
                TTI_ELWADD(0, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_7, 0);   // Phase-0 main partial += both
                TTI_MOVD2B(0, 0, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, p1 + 8); // Phase-1 split partial to SrcB rows 32+
                if (operandB_face_r_dim == 8)
                {
                    TTI_MOVD2B(0, 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, p1 + 8 + 4);
                }
                TTI_ZEROSRC(0, 1, 0, 1);
            }
            else
            {
                // Finalization phase, as in custom_mm_configure_mop
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
                TTI_MOVD2B(0, 0, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 0 + 8);   // F0 split partial to SrcB rows 32+
                TTI_MOVD2B(0, 16, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8); // F1 split partial to SrcB rows 48+
                if (operandB_face_r_dim == 8)
                {
                    TTI_MOVD2B(0, 0 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 0 + 8 + 4);
                    TTI_MOVD2B(0, 16 + 4, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16 + 8 + 4);
                }
                TTI_ZEROSRC(0, 1, 0, 1);
                TTI_ELWADD(0, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_6, 0);
                TTI_ELWADD(1, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0);
            }
        });

    // All but the last MVMUL from the replay buffer, then the last, which ends the tile or the inner dimension
    const std::uint32_t mvmul_base      = TT_OP_REPLAY(ckernel::math::replay_buf_offset + 0, CUSTOM_MM_HIFI2_NUM_MVMULS - 1, 0, 0);
    const std::uint32_t mvmul_end_tile  = TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_2, 0);
    const std::uint32_t mvmul_end_block = TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);

    ckernel_template tmp = ckernel_template(1, ct_dim, mvmul_base, mvmul_end_tile);
    tmp.set_last_inner_loop_instr(mvmul_end_block);
    tmp.set_last_outer_loop_instr(mvmul_end_block);

    tmp.program();
}

/**
 * @brief Configure the math thread for custom_mm: programs address mods and the MVMUL MOP.
 *
 * @tparam transpose: Transpose in1 faces during the multiply.
 * @tparam layout: DEST layout of the output tiles, see CustomMmDestLayout. Pack with the same layout through
 *                 @ref _llk_pack_custom_mm_init_.
 * @tparam clear_src: Give back the SrcB bank the unpack init's first clear hands over. No default: it must match the
 *                    clear_src of the unpack init.
 * @param operandB_face_r_dim: Face row count of in0 (SrcB), one of {1, 2, 4, 8}.
 * @param ct_dim: Number of output column tiles, 1 to 34.
 * @param in1_num_faces: Faces in an in1 (SrcA) tile: 4 for [32, 32], 2 for [32, 16] ([16, 32] with transpose),
 *                       which gives [M, 16] output tiles.
 * @tparam fidelity: LoFi or HiFi2; HiFi2 needs a SplitAcc layout and 4-face in1. Pass the same to @ref _llk_math_custom_mm_.
 * @tparam hifi2_dest_scratch: HiFi2 DenseSplitAcc with 16-bit DEST only: run fidelity phase 1 on scratch rows in the
 *                             upper half of the DEST bank when ct_dim is 2 to 8 (see @ref _llk_math_custom_mm_ for the
 *                             rows the caller reserves). Pass the same to @ref _llk_math_custom_mm_.
 * @note Establishes the operand-driven default Src zero-substitution state, which @ref _llk_math_custom_mm_ asserts
 *       under LLK asserts. Re-run this init after any math op that leaves the flag at keep (a copy init does).
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_custom_mm_init_, giving it the same face count.
 */
template <bool transpose, CustomMmDestLayout layout, bool clear_src, MathFidelity fidelity = MathFidelity::LoFi, bool hifi2_dest_scratch = false>
inline void _llk_math_custom_mm_init_(
    const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim = 1, const std::uint32_t in1_num_faces = TILE_NUM_FACES)
{
    LLK_ASSERT(ct_dim >= 1 && ct_dim <= CUSTOM_MM_MAX_CT_DIM, "custom_mm: ct_dim must be 1 to 34");
    LLK_ASSERT(custom_mm_legal_in1_num_faces(in1_num_faces), "custom_mm: in1 must have 4 faces, or 2 for a [32, 16] tile");
    custom_mm_check_fidelity<layout, fidelity, hifi2_dest_scratch>();
    LLK_ASSERT(!hifi2_dest_scratch || !llk_assert_fp32_dest_acc_en, "custom_mm: hifi2_dest_scratch needs a 16-bit DEST");
    LLK_ASSERT_BLOCK(llk_assert_custom_mm_math_mode = custom_mm_math_mode(fidelity, hifi2_dest_scratch));
    LLK_ASSERT_BLOCK(custom_mm_note_replay_load(fidelity));
    custom_mm_configure_addrmod<transpose, layout>();
    if constexpr (fidelity == MathFidelity::HiFi2)
    {
        LLK_ASSERT(!custom_mm_narrow(in1_num_faces), "custom_mm: HiFi2 needs a 4-face in1");
        bool phase1_separate = false;
        if constexpr (hifi2_dest_scratch)
        {
            phase1_separate = custom_mm_hifi2_dense_phase1_scratch(layout, ct_dim);
        }
        else if constexpr (layout == CustomMmDestLayout::DefaultSplitAcc)
        {
            phase1_separate = custom_mm_hifi2_phase1_rows(layout, operandB_face_r_dim, ct_dim);
        }
        custom_mm_configure_hifi2_addrmod<layout>(phase1_separate);
        custom_mm_configure_hifi2_mop<layout>(operandB_face_r_dim, ct_dim, phase1_separate);
    }
    else if (custom_mm_narrow(in1_num_faces))
    {
        custom_mm_configure_narrow_addrmod<layout>();
        custom_mm_configure_narrow_mop(operandB_face_r_dim, ct_dim);
    }
    else
    {
        custom_mm_configure_mop<custom_mm_split_acc(layout)>(operandB_face_r_dim, ct_dim);
    }

    if constexpr (clear_src)
    {
        // Give back the SrcB bank that the unpack init's first clear handed over.
        // MATH first, so the previous op's last SrcB flip has landed before SRCB_VLD is tested.
        hal::sync::wait::stall<hal::sync::StallTarget::Math, hal::sync::StallCondition::MathIdle | hal::sync::StallCondition::SrcBValid>();
        namespace rwc = hal::counters::rwc;
        rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::B}>();
    }

    hal_lib::reset_counters_abd_f();

    // A preceding datacopy leaves the Src zero flag at keep; MVMUL needs the operand-driven value.
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Run the custom_mm MVMUL MOP over kt_dim k-tiles into DEST.
 *
 * @tparam layout: Must match the init.
 * @tparam finalize: Merge the split accumulators at the end of the call; defaults to true for the SplitAcc layouts,
 *                  which alone allow it. Pass false on all but the last of several calls accumulating into the
 *                  same tiles.
 * @param operandB_face_r_dim: Face row count of in0 (SrcB), one of {1, 2, 4, 8}.
 * @param dst_index: First DEST output tile, counted in custom_mm_tile_rows of the layout.
 * @param kt_dim: Number of k-tiles to accumulate, 1 or more.
 * @param ct_dim: Number of output column tiles; must match the init, whose MOP bakes it in.
 * @param in1_num_faces: Faces in an in1 tile, 4 or 2; must match the init.
 * @tparam fidelity: Must match the init.
 * @tparam hifi2_dest_scratch: Must match the init.
 * @note Call @ref _llk_math_custom_mm_init_ first, and again after any other math op (a copy init leaves the Src
 *       zero flag at keep).
 * @note With hifi2_dest_scratch (16-bit DEST DenseSplitAcc HiFi2), ct_dim in 2..8 and dst_index + ct_dim <= 8, a
 *       finalizing call runs fidelity phase 1 on rows 256 + dst_index*32 .. 256 + (dst_index + ct_dim)*32 - 1 of the
 *       acquired DEST bank as scratch, clearing them before and after use; callers must not hold live data in those
 *       upper-half rows during the call, but may leave dead data there. finalize = false calls, and calls with
 *       dst_index + ct_dim > 8, keep phase 1 on the output rows, so no partials carry over between calls in the
 *       scratch rows. Such a call switches the init's scratch schedule to the shared-rows one on entry and back on
 *       exit, each switch behind a math drain, so a K split into finalize = false calls pays two switches per call;
 *       the opt-in pays off for full-K finalizing calls. Without hifi2_dest_scratch DenseSplitAcc keeps phase 1 on
 *       the output rows.
 * @note In DefaultSplitAcc HiFi2 with in0 faces under 8 rows and ct_dim >= 2, every call runs fidelity phase 1 on rows
 *       +32..+63 of each output tile, which the matmul then owns along with the output rows: they carry the phase-1
 *       partials from the first call of a chain (finalize = false calls included) to its finalize and are not
 *       cleared, so they must be zero at the start of the chain, like the output rows. Dead data there (e.g. faces 2
 *       and 3 of a 4-face tile copied in earlier in the acquire) would be folded into the output.
 * @note Callers that know the DEST sync mode should also assert @ref custom_mm_fits_dest.
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_custom_mm_.
 */
template <
    CustomMmDestLayout layout = CustomMmDestLayout::Default,
    bool finalize             = custom_mm_split_acc(layout),
    MathFidelity fidelity     = MathFidelity::LoFi,
    bool hifi2_dest_scratch   = false>
inline void _llk_math_custom_mm_(
    const std::uint32_t operandB_face_r_dim,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim        = 1,
    const std::uint32_t in1_num_faces = TILE_NUM_FACES)
{
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "custom_mm: Src zero-substitution flag does not hold the operand-driven value; an op between the init and "
        "this call left it at keep, so denormal Src operands would not be flushed");
    LLK_ASSERT(kt_dim >= 1, "custom_mm: kt_dim must be at least 1");
    LLK_ASSERT(custom_mm_legal_in1_num_faces(in1_num_faces), "custom_mm: in1 must have 4 faces, or 2 for a [32, 16] tile");
    custom_mm_check_fidelity<layout, fidelity, hifi2_dest_scratch>();
    LLK_ASSERT(fidelity == MathFidelity::LoFi || !custom_mm_narrow(in1_num_faces), "custom_mm: HiFi2 needs a 4-face in1");
    LLK_ASSERT(
        llk_assert_custom_mm_math_mode != CUSTOM_MM_MATH_MODE_REPLAY_OVERWRITTEN,
        "custom_mm: custom_mm_reuse_dest_srcb loaded its replay program over this HiFi2 one; run the init again");
    LLK_ASSERT(
        llk_assert_custom_mm_math_mode == custom_mm_math_mode(fidelity, hifi2_dest_scratch),
        "custom_mm: fidelity and hifi2_dest_scratch must match the init, whose replay and MOP they select");

    bool init_phase1_scratch = false;
    bool run_phase1_separate = false;
    if constexpr (hifi2_dest_scratch)
    {
        // Scratch rows never carry partials from one call to the next, so a call cannot pick up what an earlier op
        // left there: a finalize = false call keeps phase 1 on the output rows, and a finalizing call clears its
        // scratch before the first MVMUL. Its phase-1 partials then hold only this call's k-tiles, and the finalize
        // adds them to the output rows, which hold all calls' phase-0 partials and earlier calls' phase-1 ones.
        init_phase1_scratch = custom_mm_hifi2_dense_phase1_scratch(layout, ct_dim);
        run_phase1_separate = finalize && init_phase1_scratch && (dst_index + ct_dim <= CUSTOM_MM_HIFI2_DENSE_SCRATCH_MAX_TILES);
        if (init_phase1_scratch && !run_phase1_separate)
        {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
            if constexpr (finalize)
            {
                custom_mm_configure_hifi2_addrmod<layout>(false);
                custom_mm_configure_hifi2_mop<layout>(operandB_face_r_dim, ct_dim, false);
            }
            else
            {
                // Without the finalize only the MOP runs, whose MVMULs both schedules share; only ADDR_MOD_4 differs.
                custom_mm_set_hifi2_phase1_addrmod<layout>(false);
            }
        }
    }
    else if constexpr (fidelity == MathFidelity::HiFi2 && layout == CustomMmDestLayout::DefaultSplitAcc)
    {
        run_phase1_separate = custom_mm_hifi2_phase1_rows(layout, operandB_face_r_dim, ct_dim);
    }

    const std::uint32_t replay_buf_len = custom_mm_replay_buf_len(operandB_face_r_dim, in1_num_faces, fidelity == MathFidelity::HiFi2, run_phase1_separate);
    static_assert(!finalize || custom_mm_split_acc(layout), "custom_mm: finalize merges split partials, so it needs a SplitAcc layout");
    constexpr std::uint32_t tile_rows     = custom_mm_tile_rows(layout);
    constexpr DstTileShape dst_tile_shape = tile_rows == 16 ? DstTileShape::Tile16x16 : (tile_rows == 32 ? DstTileShape::Tile32x16 : DstTileShape::Tile32x32);
    hal_lib::set_dst_write_addr<dst_tile_shape, UnpackDestination::SrcRegs>(dst_index);

    if constexpr (hifi2_dest_scratch)
    {
        if (run_phase1_separate)
        {
            // After set_dst_write_addr: a Face ZEROACC picks its DEST half from the math DEST offset, and before it
            // that offset is whatever the previous math op left, possibly in the other half.
            custom_mm_hifi2_clear_scratch(dst_index, ct_dim);
        }
    }

    // Run mop kt_dim - 1 times, the last inner dim is handled separately to choose whether to run finalization or not
    for (std::uint32_t i = 0; i < kt_dim - 1; i++)
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }

    if constexpr (finalize)
    {
        // Move to next face in all three regs, used for final accumulation
        constexpr hal_lib::addr_mod::Math next_face_all {.srca = {.incr = 16}, .srcb = {.incr = 16}, .dest = {.incr = 16}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod6, next_face_all>();

        if (run_phase1_separate)
        {
            // The HiFi2 MVMULs, then the replayed finalize of each output face and its closing ELWADD, which moves on
            // to the next face (ADDR_MOD_6), the next tile (ADDR_MOD_2) or, on the last tile, ends the block (ADDR_MOD_3)
            const std::uint32_t face_start = ckernel::math::replay_buf_offset + CUSTOM_MM_HIFI2_NUM_MVMULS;
            const std::uint32_t face_len   = custom_mm_hifi2_face_finalize_len(operandB_face_r_dim);
            for (std::uint32_t i = 0; i < ct_dim - 1; i++)
            {
                TT_REPLAY(ckernel::math::replay_buf_offset, CUSTOM_MM_HIFI2_NUM_MVMULS, 0, 0);
                TT_REPLAY(face_start, face_len, 0, 0);
                TTI_ELWADD(0, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_6, 0);
                TT_REPLAY(face_start, face_len, 0, 0);
                TTI_ELWADD(1, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0);
            }
            TT_REPLAY(ckernel::math::replay_buf_offset, CUSTOM_MM_HIFI2_NUM_MVMULS, 0, 0);
            TT_REPLAY(face_start, face_len, 0, 0);
            TTI_ELWADD(0, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_6, 0);
            TT_REPLAY(face_start, face_len, 0, 0);
            TTI_ELWADD(3, 1, p_elwise::SRCB_NO_BCAST, ADDR_MOD_3, 0);

            if constexpr (hifi2_dest_scratch)
            {
                // Clear the upper-half scratch faces so subsequent ops in the same acquire_dst see zeroed DEST rows.
                custom_mm_hifi2_clear_scratch(dst_index, ct_dim);
            }
        }
        else
        {
            // Run the full replay ct_dim - 1 times as it has the full finalization sequence for cases where SrcB is reused
            for (std::uint32_t i = 0; i < ct_dim - 1; i++)
            {
                hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len});
            }
            // Run the full replay - the last ELWADD as it differs on the last ct_dim iteration and is issued directly after
            hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len - 1});
            hal_lib::custom_mm_elwadd_acc<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::Both>();
        }

        // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
        hal_lib::addr_mod::restore_addr_mod6();
    }
    else
    {
        // Just run another mop iteration if not finalizing
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }

    if constexpr (hifi2_dest_scratch)
    {
        if (init_phase1_scratch && !run_phase1_separate)
        {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
            if constexpr (finalize)
            {
                custom_mm_configure_hifi2_addrmod<layout>(true);
                custom_mm_configure_hifi2_mop<layout>(operandB_face_r_dim, ct_dim, true);
                LLK_ASSERT_BLOCK(custom_mm_note_replay_load(fidelity));
            }
            else
            {
                custom_mm_set_hifi2_phase1_addrmod<layout>(true);
            }
        }
    }
}
