// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "llk_math_common.h"

using namespace ckernel;

namespace hal_lib
{
namespace generalized_moe_gate_transpose
{
namespace move = hal::move;

template <typename = void>
inline __attribute__((always_inline)) void transpose_srcb()
{
    hal::tensix_registers::SrcB.transpose();
}

inline constexpr std::uint32_t TRNSPSRCB = hal::tensix_registers::SrcB.operation().transpose();

// SrcB face 1 is the transpose scratch.
inline constexpr std::uint32_t scratch = move::face(1).row(0);

// Dst rows Base..Base+7, one row each, onto the even scratch rows 16, 18, ..., 30.
template <std::uint32_t Base>
inline constexpr hal_lib::Strided<move::Dst, move::SrcB> rows_to_even_scratch {
    .first       = {.from_row = Base, .to_row = scratch, .number_of_rows = move::rows::One, .address_modifier = hal::AddressModifier::AddrMod3},
    .count       = 8,
    .from_stride = 1,
    .to_stride   = 2};

// The even scratch rows back onto Dst rows Base..Base+7; the last move advances the Dst base by ADDR_MOD_2.
template <std::uint32_t Base>
inline constexpr hal_lib::Strided<move::SrcB, move::Dst> even_scratch_to_rows {
    .first                  = {.from_row = scratch, .to_row = Base, .number_of_rows = move::rows::One, .address_modifier = hal::AddressModifier::AddrMod3},
    .count                  = 8,
    .from_stride            = 2,
    .to_stride              = 1,
    .final_address_modifier = hal::AddressModifier::AddrMod2};

// The same four Dst rows from Row onto the first and the last four scratch rows (16..19 and 28..31).
template <std::uint32_t Row>
inline constexpr hal_lib::Strided<move::Dst, move::SrcB> four_rows_to_scratch_ends {
    .first       = {.from_row = Row, .to_row = scratch, .number_of_rows = move::rows::Four, .address_modifier = hal::AddressModifier::AddrMod3},
    .count       = 2,
    .from_stride = 0,
    .to_stride   = 12};

template <typename = void>
inline __attribute__((always_inline)) void wait_sfpu_math_srcb()
{
    namespace sync = hal::sync;
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle | sync::StallCondition::MathIdle | sync::StallCondition::SrcBValid>();
}
} // namespace generalized_moe_gate_transpose
} // namespace hal_lib

namespace ckernel
{

constexpr std::uint32_t transpose_dest_tile_offset = 64; // 1 tile x 64 rows per tile

// Configure address modifiers for single face transpose
template <bool is_32bit>
inline void generalized_moe_gate_transpose_dest_single_face_configure_addrmod()
{
    namespace addr_mod = hal_lib::addr_mod;

    constexpr addr_mod::Math next_dest_tile {.dest = {.incr = transpose_dest_tile_offset}};
    constexpr addr_mod::Math hold {};
    addr_mod::set<hal::AddressModifier::AddrMod2, next_dest_tile>();
    addr_mod::set<hal::AddressModifier::AddrMod3, hold>();
}

template <std::uint32_t num_tiles = 1, bool is_32bit>
inline void generalized_moe_gate_transpose_dest_single_face_step0_configure_mop()
{
    namespace mop    = hal::mop;
    namespace replay = hal::replay;

    static_assert(!is_32bit, "32-bit is not supported for single face transpose");
    // For 16-bit data, simple single-pass transpose
    // Load replay buffer with the transpose sequence for one 16x16 face (face 0: rows 0-15)
    replay::record<replay::BufferRange {ckernel::math::replay_buf_offset, 16}>(
        []
        {
            hal_lib::move<hal_lib::generalized_moe_gate_transpose::rows_to_even_scratch<0>>();
            hal_lib::move<hal_lib::generalized_moe_gate_transpose::even_scratch_to_rows<0>>();
        });

    constexpr std::uint32_t d2b_instr = replay::get_operation(replay::BufferRange {ckernel::math::replay_buf_offset, 8});
    constexpr std::uint32_t b2d_instr = replay::get_operation(replay::BufferRange {ckernel::math::replay_buf_offset + 8, 8});

    mop::program(mop::loop(num_tiles, mop::loop(1, d2b_instr, hal_lib::generalized_moe_gate_transpose::TRNSPSRCB), b2d_instr));
}

template <std::uint32_t num_tiles = 1, bool is_32bit>
inline void generalized_moe_gate_transpose_dest_single_face_step1_configure_mop()
{
    namespace mop    = hal::mop;
    namespace replay = hal::replay;

    static_assert(!is_32bit, "32-bit is not supported for single face transpose");
    // For 16-bit data, simple single-pass transpose
    // Load replay buffer with the transpose sequence for one 16x16 face (face 0: rows 0-15)
    constexpr replay::BufferRange range {ckernel::math::replay_buf_offset, 11};
    replay::record<range>(
        []
        {
            // After the transpose the first 2 rows land in the first 2 columns, the last 2 rows in the last 2 columns
            hal_lib::move<hal_lib::generalized_moe_gate_transpose::four_rows_to_scratch_ends<0>>();
            hal_lib::generalized_moe_gate_transpose::transpose_srcb();
            hal_lib::move<hal_lib::generalized_moe_gate_transpose::even_scratch_to_rows<0>>();
        });

    mop::program(mop::loop(num_tiles, mop::loop(1, replay::get_operation(range))));
}

// step1_hi: clone of step1 with two knobs:
//   d2b_dst  = MOVD2B source DEST row (which 4 groups to read; post-step0 group g is at row g).
//   b2d_base = MOVB2D output DEST row base (where to write the resulting run; step1 uses 0).
// The output base lets the LOW half write its run to rows 8-15 (b2d_base=8) so it does NOT clobber
// the post-step0 groups 4-7 sitting at rows 4-7 — which the HIGH half (d2b_dst=4) then reads.
template <std::uint32_t num_tiles, bool is_32bit, std::uint32_t d2b_dst, std::uint32_t b2d_base>
inline void generalized_moe_gate_transpose_dest_single_face_step1_hi_configure_mop()
{
    namespace mop    = hal::mop;
    namespace replay = hal::replay;

    static_assert(!is_32bit, "32-bit is not supported for single face transpose");
    constexpr replay::BufferRange range {ckernel::math::replay_buf_offset, 11};
    replay::record<range>(
        []
        {
            hal_lib::move<hal_lib::generalized_moe_gate_transpose::four_rows_to_scratch_ends<d2b_dst>>();
            hal_lib::generalized_moe_gate_transpose::transpose_srcb();
            hal_lib::move<hal_lib::generalized_moe_gate_transpose::even_scratch_to_rows<b2d_base>>();
        });

    mop::program(mop::loop(num_tiles, mop::loop(1, replay::get_operation(range))));
}

// Plain (non-transposed) FPU copy of 4 DEST rows [src..src+3] -> [dst..dst+3], across the 3 data
// regions (scores/indices/bias, via num_tiles + the ADDR_MOD_2 base advance). Used to stash/restore
// data in rows 8-15 — which the SFPU merge cannot address (SFPU offsets >=8 wrap) but the FPU can —
// during the ungrouped two-half assembly. src/dst must be 4-row aligned (0,4,8,12).
template <std::uint32_t num_tiles, bool is_32bit, std::uint32_t src, std::uint32_t dst, std::uint32_t srcb = 16>
inline void generalized_moe_gate_copy4rows_configure_mop()
{
    namespace mop    = hal::mop;
    namespace replay = hal::replay;

    static_assert(!is_32bit, "32-bit is not supported");
    // srcb selects the 4-row SrcB scratch window (16/20/24/28). Back-to-back copy4rows calls use
    // DISJOINT srcb windows so a later MOVB2D cannot read a previous copy's SrcB leftover.
    // Dst rows src..src+3 into the SrcB window, then back one row at a time onto dst..dst+3 (no transpose); the
    // last move advances the Dst base by ADDR_MOD_2.
    constexpr hal::move::Transfer<hal::move::Dst, hal::move::SrcB> stash_four_rows {
        .from_row = src, .to_row = srcb, .number_of_rows = hal::move::rows::Four, .address_modifier = hal::AddressModifier::AddrMod3};
    constexpr hal_lib::Strided<hal::move::SrcB, hal::move::Dst> restore_four_rows {
        .first                  = {.from_row = srcb, .to_row = dst, .number_of_rows = hal::move::rows::One, .address_modifier = hal::AddressModifier::AddrMod3},
        .count                  = 4,
        .final_address_modifier = hal::AddressModifier::AddrMod2};
    constexpr replay::BufferRange range {ckernel::math::replay_buf_offset, 5};
    replay::record<range>(
        []
        {
            hal::fpu::MatrixUnit.transfer<stash_four_rows>();
            hal_lib::move<restore_four_rows>();
        });
    mop::program(mop::loop(num_tiles, mop::loop(1, replay::get_operation(range))));
}

template <std::uint32_t num_tiles = 1, bool is_32bit>
inline void generalized_moe_gate_transpose_dest_single_face_step2_configure_mop()
{
    namespace mop    = hal::mop;
    namespace replay = hal::replay;

    static_assert(!is_32bit, "32-bit is not supported for single face transpose");
    // Dst rows 0..7 into the scratch face (two four-row moves), and after the transpose its first row back onto Dst
    // row 0, advancing the Dst base by ADDR_MOD_2.
    constexpr hal::move::Span<hal::move::Dst, hal::move::SrcB> eight_rows_to_scratch {
        .from_row         = 0,
        .to_row           = hal_lib::generalized_moe_gate_transpose::scratch,
        .rows             = hal::move::rows::Eight,
        .address_modifier = hal::AddressModifier::AddrMod3};
    constexpr hal::move::Transfer<hal::move::SrcB, hal::move::Dst> first_scratch_row_to_row0 {
        .from_row         = hal_lib::generalized_moe_gate_transpose::scratch,
        .to_row           = 0,
        .number_of_rows   = hal::move::rows::One,
        .address_modifier = hal::AddressModifier::AddrMod2};
    constexpr replay::BufferRange range {ckernel::math::replay_buf_offset, 4};
    replay::record<range>(
        []
        {
            hal_lib::move<eight_rows_to_scratch>();
            hal_lib::generalized_moe_gate_transpose::transpose_srcb();
            hal::fpu::MatrixUnit.transfer<first_scratch_row_to_row0>();
        });

    mop::program(mop::loop(num_tiles, mop::loop(1, replay::get_operation(range))));
}

// Initialize for single face transpose
template <bool is_32bit = false>
inline void _llk_math_generalized_moe_gate_transpose_dest_single_face_common_init_()
{
    generalized_moe_gate_transpose_dest_single_face_configure_addrmod<is_32bit>();
}

// Initialize for single face transpose
template <bool is_32bit = false>
inline void _llk_math_generalized_moe_gate_transpose_dest_single_face_step0_init_()
{
    generalized_moe_gate_transpose_dest_single_face_step0_configure_mop<4, is_32bit>();
    // Transpose-dest is a data-movement op -> PRESERVE. Route through the tracker (not a raw write) so a
    // later matmul/eltwise-binary re-establishes DEFAULT instead of skipping and inheriting this keep flag.
    ckernel::math::_configure_preserve_zero_flag_state_();
}

// Initialize for single face transpose
template <bool is_32bit = false>
inline void _llk_math_generalized_moe_gate_transpose_dest_single_face_step1_init_()
{
    generalized_moe_gate_transpose_dest_single_face_step1_configure_mop<3, is_32bit>();
}

// Initialize for single face transpose
template <bool is_32bit = false, std::uint32_t num_tiles = 3>
inline void _llk_math_generalized_moe_gate_transpose_dest_single_face_step2_init_()
{
    // num_tiles=3: transpose scores(0) + idx(1) + BIAS(2). The bias (tile 2) MUST be math->standard'd too,
    // else the combine's bias round-trip packs a math-layout bias -> 2-period-corrupted sort key (the 256
    // output path never reads bias, so num_tiles=2 was enough there; the >256 combine merge sorts by bias).
    static_assert(num_tiles == 2 || num_tiles == 3, "step2 transposes scores/indices and optionally bias");
    generalized_moe_gate_transpose_dest_single_face_step2_configure_mop<num_tiles, is_32bit>();
}

// copy4rows init/runner.
template <std::uint32_t src = 0, std::uint32_t dst = 0, bool is_32bit = false, std::uint32_t srcb = 16>
inline void _llk_math_generalized_moe_gate_copy4rows_init_()
{
    generalized_moe_gate_copy4rows_configure_mop<3, is_32bit, src, dst, srcb>();
}

template <bool is_fp32_dest_acc_en, bool is_32bit = false>
inline void _llk_math_generalized_moe_gate_copy4rows_()
{
    static_assert(!(is_32bit || is_fp32_dest_acc_en), "32-bit / fp32 dest accum not supported");
    hal_lib::reset_counters_abd_f();
    hal_lib::generalized_moe_gate_transpose::wait_sfpu_math_srcb();
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
}

// step1_hi init/runner — tunable knobs (d2b_dst, b2d_base) for the high-group experiment.
template <std::uint32_t d2b_dst = 0, std::uint32_t b2d_base = 24, bool is_32bit = false>
inline void _llk_math_generalized_moe_gate_transpose_dest_single_face_step1_hi_init_()
{
    generalized_moe_gate_transpose_dest_single_face_step1_hi_configure_mop<3, is_32bit, d2b_dst, b2d_base>();
}

template <bool is_fp32_dest_acc_en, bool is_32bit = false>
inline void _llk_math_generalized_moe_gate_transpose_dest_single_face_step1_hi_()
{
    static_assert(!(is_32bit || is_fp32_dest_acc_en), "32-bit and fp32 dest accum enable are not supported for single face transpose");
    hal_lib::reset_counters_abd_f();
    hal_lib::generalized_moe_gate_transpose::wait_sfpu_math_srcb();
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
}

template <bool is_fp32_dest_acc_en, bool is_32bit = false>
inline void _llk_math_generalized_moe_gate_transpose_dest_single_face_step0_()
{
    static_assert(!(is_32bit || is_fp32_dest_acc_en), "32-bit and fp32 dest accum enable are not supported for single face transpose");
    hal_lib::reset_counters_abd_f();

    // Wait for SFPU and SrcB to be available
    hal_lib::generalized_moe_gate_transpose::wait_sfpu_math_srcb();

    // Run the 16-bit single-face transpose MOP
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
}

// Perform in-place transpose on face 0 (rows 0-15) of a single tile in DEST
// dst_index: The tile index in DEST register buffer (0, 1, 2, ...)
//            The function transposes face 0 of the specified tile
template <bool is_fp32_dest_acc_en, bool is_32bit = false>
inline void _llk_math_generalized_moe_gate_transpose_dest_single_face_step1_()
{
    static_assert(!(is_32bit || is_fp32_dest_acc_en), "32-bit and fp32 dest accum enable are not supported for single face transpose");

    hal_lib::reset_counters_abd_f();

    // Wait for SFPU and SrcB to be available
    hal_lib::generalized_moe_gate_transpose::wait_sfpu_math_srcb();

    // Run the 16-bit single-face transpose MOP
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
}

// Perform in-place transpose on face 0 (rows 0-15) of a single tile in DEST
// dst_index: The tile index in DEST register buffer (0, 1, 2, ...)
//            The function transposes face 0 of the specified tile
template <bool is_fp32_dest_acc_en, bool is_32bit = false>
inline void _llk_math_generalized_moe_gate_transpose_dest_single_face_step2_()
{
    namespace rwc = hal::counters::rwc;

    static_assert(!(is_32bit || is_fp32_dest_acc_en), "32-bit and fp32 dest accum enable are not supported for single face transpose");

    hal_lib::reset_counters_abd_f();

    // Wait for SFPU and SrcB to be available
    hal_lib::generalized_moe_gate_transpose::wait_sfpu_math_srcb();

    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}>();
}

} // namespace ckernel
