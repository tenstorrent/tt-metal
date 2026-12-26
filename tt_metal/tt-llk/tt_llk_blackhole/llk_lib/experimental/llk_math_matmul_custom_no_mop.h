// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "llk_math_matmul.h" // tiny-tile addrmods: tile-shape-aware matmul_configure_addrmod reused for 16x32 tiny tiles
#include "llk_matmul_config.h"

using namespace ckernel;

namespace hal_lib
{

// The MVMUL releasing SrcA when reuse_a, else SrcB, chosen at runtime
template <hal::AddressModifier AddrMode>
inline __attribute__((always_inline)) void no_mop_mvmul_release(const bool reuse_a)
{
    if (reuse_a)
    {
        matmul_mvmul<AddrMode, hal::fpu::SourceRelease::SrcA>();
    }
    else
    {
        matmul_mvmul<AddrMode, hal::fpu::SourceRelease::SrcB>();
    }
}

// Reset SrcA/SrcB/Dest and the fidelity phase, releasing one source.
template <hal::counters::rwc::Src Flip>
inline __attribute__((always_inline)) void no_mop_reset_abd_f_release()
{
    namespace rwc = hal::counters::rwc;
    constexpr rwc::MathCounter c {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = Flip, .clear_fidelity = true};
    rwc::set<c>();
}

} // namespace hal_lib

// Helper functions for math fidelity
constexpr int get_math_num_fidelity_phases(const MathFidelity math_fidelity)
{
    // LoFi = 0 has 0 fidelity phases
    // HiFi2 = 1 has 1 phase, HiFi3 = 2 has 2 phases, HiFi4 = 3 has 3 phases
    return ckernel::to_underlying(math_fidelity);
}

// Compute the linear-dest row stride for no-MOP matmul (0 = disabled).
// Every tile slot in DEST is 64 rows (DstTileShape::Tile32x32) regardless of tiny-tile face count.
template <bool In1Alt = false>
inline constexpr std::uint32_t matmul_no_mop_linear_dst_stride(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM)
{
    const std::uint32_t num_tiles = ct_dim * rt_dim;
    const bool reuse_a            = ct_dim >= rt_dim;
    const std::uint32_t stride    = (reuse_a ? 1u : ct_dim) << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
    const bool tile_supported     = In1Alt || matmul_linear_dst_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim);
    if (num_tiles <= 1 || !tile_supported || stride > DEST_INCR_MASK)
    {
        return 0;
    }
    return stride;
}

inline void matmul_validate_no_mop_contract(
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    LLK_ASSERT(
        in0_tile_r_dim == TILE_R_DIM && in0_tile_c_dim == TILE_C_DIM && in1_tile_r_dim == TILE_R_DIM && in1_tile_c_dim == TILE_C_DIM && !partial_face,
        "Blackhole custom no-mop matmul currently supports only full 32x32 tiles with partial_face disabled");
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL, bool In1Alt = false, bool WriteBias = false>
inline void matmul_configure_addrmod_no_mop(
    const bool transpose,
    const std::uint32_t in0_tile_r_dim    = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim    = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim    = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim    = TILE_C_DIM,
    const bool partial_face               = false,
    const std::uint32_t linear_dst_stride = 0)
{
    static_assert(THROTTLE_LEVEL >= 0 && THROTTLE_LEVEL <= 5, "THROTTLE_LEVEL must be in range [0, 5]");

    constexpr bool high_fidelity     = math_fidelity != MathFidelity::LoFi;
    constexpr int fidelity_increment = high_fidelity ? 1 : 0;

    // For 16x32 tiny tiles (or any non-full-tile geometry) delegate to the tile-shape-aware regular
    // matmul address-modifier programming. That path programs the SrcB cr-reset / reduced increments
    // so the fixed no-mop replay stays confined to the tile's actual face-rows.
    // Note: no-MOP matmul intentionally NEVER touches ADDR_MOD_3 so SDPA's
    // reduce_max_row_configure_addrmod_reinit_minimal() retains its +20 DEST jump across transitions.
    const bool is_full_tile =
        (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM) && !partial_face;
    if (!is_full_tile)
    {
        matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*ROW_MOP*/, In1Alt, WriteBias>(
            transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, 0u /*linear_dst_stride*/);
        if constexpr (THROTTLE_LEVEL == 0 && high_fidelity)
        {
            if (linear_dst_stride != 0)
            {
                // Preserve dest_cr across fidelity phases of the same tile.
                constexpr hal_lib::addr_mod::Math rewind_src_dest_cr_next_fidelity {
                    .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = 1}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_src_dest_cr_next_fidelity, WriteBias>();
            }
        }
        return;
    }

    // MVMUL does D = B*A

    // Inner Loop --> 32/8 = 4 times for the full 32x16 face
    // DEST -- 8 rows are calculated each time
    // SRCB -- 8 rows are needed
    // SRCA -- full 16x16 gets used -- hardware will pair cols of A with rows of B
    // D[8,16] = B[8,16] * A[16,16]
    constexpr hal_lib::addr_mod::Math step_srcb_dest_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod0, step_srcb_dest_rows, WriteBias>();

    if constexpr (THROTTLE_LEVEL == 0 && high_fidelity)
    {
        if (linear_dst_stride != 0)
        {
            // Preserve dest_cr across fidelity phases of the same tile (execute steps dest via ADDR_MOD_6).
            constexpr hal_lib::addr_mod::Math rewind_src_dest_cr_next_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_src_dest_cr_next_fidelity, WriteBias>();
        }
        else
        {
            constexpr hal_lib::addr_mod::Math rewind_all_next_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_all_next_fidelity, WriteBias>();
        }
    }
    else
    {
        // reset all, increment fidelity if we have more fidelity phases
        constexpr hal_lib::addr_mod::Math rewind_all_next_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = fidelity_increment}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_all_next_fidelity, WriteBias>();
    }

    if (transpose)
    {
        constexpr hal_lib::addr_mod::Math next_srca_face_transposed_rewind_srcb {.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod1, next_srca_face_transposed_rewind_srcb, WriteBias>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Math next_srca_face_rewind_srcb {.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod1, next_srca_face_rewind_srcb, WriteBias>();
    }

    constexpr hal_lib::addr_mod::Math rewind_srca_next_srcb_half {.srca = {.cr = 1}, .srcb = {.incr = 32, .cr = 1}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod2, rewind_srca_next_srcb_half, WriteBias>();

    if (transpose)
    {
        constexpr hal_lib::addr_mod::Math wrap_srcb_transposed {.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, wrap_srcb_transposed, WriteBias>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Math wrap_srcb {.srca = {.incr = 32, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, wrap_srcb, WriteBias>();
    }
}

template <MathFidelity math_fidelity = MathFidelity::LoFi, int THROTTLE_LEVEL = 0, bool In1Alt = false>
inline void matmul_configure_addrmod_reinit(
    const bool transpose               = false,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false,
    const std::uint32_t ct_dim         = 1,
    const std::uint32_t rt_dim         = 1)
{
    // Reinit must restore the address-modifier contract used by replay (including ADDR_MOD_3 linear-dest stride).
    const std::uint32_t linear_dst_stride =
        (THROTTLE_LEVEL == 0) ? matmul_no_mop_linear_dst_stride(ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim) : 0u;
    matmul_configure_addrmod_no_mop<math_fidelity, THROTTLE_LEVEL, In1Alt, false /*WriteBias*/>(
        transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, linear_dst_stride);
}

// Number of MVMULs (including the trailing fidelity/clear op) in the no-mop replay image for the given
// operand geometry. Mirrors the replay_buf_len formula in the regular matmul_configure_mop so the tiny
// (16x32 / 32x16) face-row-confined sequences record and replay the correct length.
constexpr std::uint32_t matmul_no_mop_replay_len(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);
    return (is_in0_16x32 && is_in1_32x16) ? 4 : ((is_in0_16x32 || is_in1_32x16 || is_in0_32x16 || is_in1_16x32) ? (partial_face ? 4 : 8) : 16);
}

template <MathFidelity math_fidelity, bool In1Alt = false>
inline void matmul_configure_mop_custom(
    [[maybe_unused]] const std::uint32_t ct_dim,
    [[maybe_unused]] const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    // Record the shape-confined MVMUL prefix (replay_buf_len - 1 ops), plus a trailing AddrMod5 MVMUL for
    // high-fidelity non-final phases. The final releasing/dest-stepping MVMUL (AddrMod3/AddrMod5 + SrcA/SrcB/Both)
    // is emitted directly by the execute loop, making the replay image independent of reuse_a and ct_dim/rt_dim
    // while folding HiFi end-ops and linear-dest stepping onto the final MVMUL with zero per-tile SETRWC.
    constexpr bool high_fidelity = math_fidelity != MathFidelity::LoFi;

    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);

    const std::uint32_t replay_buf_len = matmul_no_mop_replay_len(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    const std::uint32_t record_len     = high_fidelity ? replay_buf_len : (replay_buf_len - 1u);

    hal::replay::record(
        hal::replay::BufferRange {ckernel::math::replay_buf_offset, record_len},
        [partial_face, is_in1_32x16, is_in0_16x32, is_in0_32x16, is_in1_16x32]
        {
            hal_lib::matmul_record_tile_mvmul_prefix<In1Alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
            if constexpr (high_fidelity)
            {
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>(); // non-final phase: rewind srca/srcb/dest_cr, fidelity++
            }
        });
}

template <int Level>
void run_throttled_sequence_no_mop();

template <>
void run_throttled_sequence_no_mop<1>()
{
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
}

template <>
void run_throttled_sequence_no_mop<2>()
{
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
}

template <>
void run_throttled_sequence_no_mop<3>()
{
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
}

template <>
void run_throttled_sequence_no_mop<4>()
{
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal::nop::thread();
}

template <>
void run_throttled_sequence_no_mop<5>()
{
    hal::nop::thread();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal::nop::thread();
}

/*
 * Programming of the MOP for the case we limit matmul compute throughput
 * Done by inserting NOP instructions between MVMUL instructions of matmul kernel
 *
 * Valid range of THROTTLE_LEVEL is {1,2,3,4,5}
 * Each value corresponds to level of throttling as:
 * Level 1: throttle to 73% of max
 * Level 2: throttle to 67% of max
 * Level 3: throttle to 50% of max
 * Level 4: throttle to 40% of max
 * Level 5: throttle to 33% of max
 */
template <int THROTTLE_LEVEL>
inline void matmul_configure_mop_throttled_no_mop()
{
    // in0 - loaded to SrcB
    // in1 - loaded to SrcA
    // Unpacker will always load faces in f0,f1,f2,f3 order
    // if in1 is transposed then faces 1&2 need to be swapped during read
    // by changing address increment amount via addr_mods
    // Col major layout in dest only impacts destination address increment
    // if col major layout faces are ordered as f0,f2,f1,f3

    static_assert((THROTTLE_LEVEL > 0) && (THROTTLE_LEVEL <= 5), "MM throttling only enabled for THROTTLE_LEVEL={1,2,3,4,5}");

    constexpr std::uint32_t replay_buf_len = (THROTTLE_LEVEL > 3) ? (1 + THROTTLE_LEVEL * 2) : ((THROTTLE_LEVEL > 1) ? (3 + THROTTLE_LEVEL * 4) : 10);

    hal::replay::record<hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len}>(
        // Lambda function to load reply buffer
        [] { run_throttled_sequence_no_mop<THROTTLE_LEVEL>(); });

    // MOP template programming removed - will use direct replay calls
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0>
inline void _llk_math_matmul_init_no_mop_(
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false,
    const std::uint32_t transpose      = 0,
    const std::uint32_t ct_dim         = 1,
    const std::uint32_t rt_dim         = 1)
{
    const std::uint32_t linear_dst_stride =
        (THROTTLE_LEVEL == 0) ? matmul_no_mop_linear_dst_stride(ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim) : 0u;
    matmul_configure_addrmod_no_mop<math_fidelity, THROTTLE_LEVEL, false /*In1Alt*/, false /*WriteBias*/>(
        transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, linear_dst_stride);
    if constexpr (THROTTLE_LEVEL > 0)
    {
        matmul_configure_mop_throttled_no_mop<THROTTLE_LEVEL>();
    }
    else
    {
        matmul_configure_mop_custom<math_fidelity, false /*In1Alt*/>(
            ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    }
    hal_lib::reset_counters_abd_f();

    // A preceding datacopy, transpose_dest or reduce may leave the Src zero flag set (keep), and a same-format
    // reconfig doesn't clear it. Reset it so MVMUL reads exponent-0 Src data as zero.
    math::_configure_default_zero_flag_state_();
}

inline void _llk_math_matmul_uninit_no_mop_()
{
    // No state to restore - all states are transient or default
}

namespace hal_lib
{

template <MathFidelity math_fidelity, hal::AddressModifier FinalAddrMod, hal::fpu::SourceRelease Release>
inline __attribute__((always_inline)) void no_mop_run_tile_dynamic(const std::uint32_t replay_buf_len)
{
    constexpr bool high_fidelity = math_fidelity != MathFidelity::LoFi;
    if constexpr (high_fidelity)
    {
        constexpr int num_fidelity_phases = get_math_num_fidelity_phases(math_fidelity);
        for (int phase = 0; phase < num_fidelity_phases - 1; ++phase)
        {
            hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len});
        }
    }
    hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len - 1u});
    hal_lib::matmul_mvmul<FinalAddrMod, Release>();
}

template <std::uint32_t EffectivePhases, std::uint32_t ReplayLen, hal::AddressModifier FinalAddrMod, hal::fpu::SourceRelease Release>
inline __attribute__((always_inline)) void no_mop_run_tile_static()
{
    if constexpr (EffectivePhases > 1u)
    {
#pragma GCC unroll 4
        for (std::uint32_t phase = 0; phase + 1u < EffectivePhases; ++phase)
        {
            hal::replay::run<hal::replay::BufferRange {ckernel::math::replay_buf_offset, ReplayLen}>();
        }
    }
    hal::replay::run<hal::replay::BufferRange {ckernel::math::replay_buf_offset, ReplayLen - 1u}>();
    hal_lib::matmul_mvmul<FinalAddrMod, Release>();
}

} // namespace hal_lib

template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0>
inline void _llk_math_matmul_no_mop_(
    std::uint32_t dst_index,
    const std::uint32_t ct_dim         = 1,
    const std::uint32_t rt_dim         = 1,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "no-MOP matmul: Src zero flag does not hold the operand-driven value; denormal Src results will differ");

    if constexpr (THROTTLE_LEVEL > 0)
    {
        // The throttled sequence's last MVMUL resets all counters, including fidelity, through ADDR_MOD_6.
        constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity, false /*WriteBias*/>();

        const bool reuse_a                     = ct_dim >= rt_dim;
        const std::uint32_t t_dim              = reuse_a ? rt_dim : ct_dim;
        const std::uint32_t rut_dim            = reuse_a ? ct_dim : rt_dim; // reuse-dim
        constexpr int num_fidelity_phases      = get_math_num_fidelity_phases(math_fidelity);
        constexpr bool high_fidelity           = math_fidelity != MathFidelity::LoFi;
        constexpr std::uint32_t replay_buf_len = (THROTTLE_LEVEL > 3) ? (1 + THROTTLE_LEVEL * 2) : ((THROTTLE_LEVEL > 1) ? (3 + THROTTLE_LEVEL * 4) : 10);

        for (std::uint32_t t = 0; t < t_dim; t++)
        {
            for (std::uint32_t rut = 0; rut < rut_dim; rut++)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + (reuse_a ? ct_dim * t + rut : t + rut * ct_dim));

                if constexpr (THROTTLE_LEVEL > 3)
                {
                    if constexpr (high_fidelity)
                    {
                        for (int phase = 0; phase < num_fidelity_phases; phase++)
                        {
                            for (std::uint32_t inner = 0; inner < 2; inner++)
                            {
                                hal::replay::run<hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len}>();
                                if (inner < 1)
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>();
                                }
                                else if (phase < num_fidelity_phases - 1)
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>();
                                }
                                else
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>();
                                }
                            }
                        }
                        if (reuse_a)
                        {
                            hal_lib::no_mop_reset_abd_f_release<hal::counters::rwc::Src::A>();
                        }
                        else
                        {
                            hal_lib::no_mop_reset_abd_f_release<hal::counters::rwc::Src::B>();
                        }
                    }
                    else
                    {
                        for (std::uint32_t inner = 0; inner < 2; inner++)
                        {
                            hal::replay::run<hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len}>();
                            if (inner < 1)
                            {
                                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>();
                            }
                            else
                            {
                                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>();
                            }
                        }
                        for (std::uint32_t inner = 0; inner < 2; inner++)
                        {
                            hal::replay::run<hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len}>();
                            if (inner < 1)
                            {
                                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>();
                            }
                            else
                            {
                                hal_lib::no_mop_mvmul_release<hal::AddressModifier::AddrMod5>(reuse_a);
                            }
                        }
                    }
                }
                else
                {
                    if constexpr (high_fidelity)
                    {
                        for (int phase = 0; phase < num_fidelity_phases; phase++)
                        {
                            for (std::uint32_t inner = 0; inner < 2; inner++)
                            {
                                hal::replay::run<hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len}>();
                                if (inner < 1)
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>();
                                }
                                else if (phase < num_fidelity_phases - 1)
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>();
                                }
                                else
                                {
                                    hal_lib::no_mop_mvmul_release<hal::AddressModifier::AddrMod6>(reuse_a);
                                }
                            }
                        }
                    }
                    else
                    {
                        for (std::uint32_t inner = 0; inner < 2; inner++)
                        {
                            hal::replay::run<hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len}>();
                            if (inner < 1)
                            {
                                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>();
                            }
                            else
                            {
                                hal_lib::no_mop_mvmul_release<hal::AddressModifier::AddrMod5>(reuse_a);
                            }
                        }
                    }
                }

                if (rut == (rut_dim - 1))
                {
                    if (reuse_a)
                    {
                        hal_lib::no_mop_reset_abd_f_release<hal::counters::rwc::Src::B>();
                    }
                    else
                    {
                        hal_lib::no_mop_reset_abd_f_release<hal::counters::rwc::Src::A>();
                    }
                }
            }
        }

        // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
        hal_lib::addr_mod::restore_addr_mod6();
        return;
    }

    // Non-throttled path (THROTTLE_LEVEL == 0): uses temporary ADDR_MOD_6 (restored on exit) so ADDR_MOD_3 stays
    // untouched for SDPA reduce_max_row_configure_addrmod_reinit_minimal(), while still folding final source release
    // (SrcA/SrcB/Both), fidelity reset, and linear-dest stepping onto the final MVMUL with zero per-tile SETRWC.
    constexpr bool high_fidelity       = math_fidelity != MathFidelity::LoFi;
    const std::uint32_t replay_buf_len = matmul_no_mop_replay_len(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

    if (ct_dim == 1 && rt_dim == 1)
    {
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
        if constexpr (high_fidelity)
        {
            constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity, false /*WriteBias*/>();
            hal_lib::no_mop_run_tile_dynamic<math_fidelity, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>(replay_buf_len);
            hal_lib::addr_mod::restore_addr_mod6();
        }
        else
        {
            hal_lib::no_mop_run_tile_dynamic<math_fidelity, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>(replay_buf_len);
        }
        return;
    }

    const bool reuse_a                    = ct_dim >= rt_dim;
    const std::uint32_t t_dim             = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t rut_dim           = reuse_a ? ct_dim : rt_dim;
    const std::uint32_t linear_dst_stride = matmul_no_mop_linear_dst_stride(ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim);

    if (linear_dst_stride != 0)
    {
        constexpr std::uint32_t fidelity_clr = high_fidelity ? 1u : 0u;
        constexpr hal_lib::addr_mod::Math rewind_src_dest_step_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.clr = fidelity_clr}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_src_dest_step_reset_fidelity, false /*WriteBias*/>(linear_dst_stride);

        if (reuse_a)
        {
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
            for (std::uint32_t t = 0; t < t_dim; ++t)
            {
                for (std::uint32_t rut = 0; rut + 1u < rut_dim; ++rut)
                {
                    hal_lib::no_mop_run_tile_dynamic<math_fidelity, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA>(replay_buf_len);
                }
                if (t + 1u < t_dim)
                {
                    hal_lib::no_mop_run_tile_dynamic<math_fidelity, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>(replay_buf_len);
                }
                else
                {
                    if constexpr (high_fidelity)
                    {
                        hal_lib::no_mop_run_tile_dynamic<math_fidelity, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>(replay_buf_len);
                        hal_lib::clear_dst_reg_addr();
                    }
                    else
                    {
                        hal_lib::no_mop_run_tile_dynamic<math_fidelity, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>(replay_buf_len);
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t t = 0; t < t_dim; ++t)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + t);
                for (std::uint32_t rut = 0; rut + 1u < rut_dim; ++rut)
                {
                    hal_lib::no_mop_run_tile_dynamic<math_fidelity, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB>(replay_buf_len);
                }
                if constexpr (high_fidelity)
                {
                    hal_lib::no_mop_run_tile_dynamic<math_fidelity, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>(replay_buf_len);
                    hal_lib::clear_dst_reg_addr();
                }
                else
                {
                    hal_lib::no_mop_run_tile_dynamic<math_fidelity, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>(replay_buf_len);
                }
            }
        }
        hal_lib::addr_mod::restore_addr_mod6();
        return;
    }

    // Non-linear fallback (e.g. !reuse_a with ct_dim * tile_rows > DEST_INCR_MASK or unsupported tile shape):
    // still folds final release (Both on end-of-rut) and HiFi fidelity reset onto the last MVMUL.
    constexpr hal::AddressModifier fallback_mod = high_fidelity ? hal::AddressModifier::AddrMod6 : hal::AddressModifier::AddrMod5;
    if constexpr (high_fidelity)
    {
        constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity, false /*WriteBias*/>();
    }
    for (std::uint32_t t = 0; t < t_dim; ++t)
    {
        for (std::uint32_t rut = 0; rut < rut_dim; ++rut)
        {
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + (reuse_a ? ct_dim * t + rut : t + rut * ct_dim));
            if (rut + 1u < rut_dim)
            {
                if (reuse_a)
                {
                    hal_lib::no_mop_run_tile_dynamic<math_fidelity, fallback_mod, hal::fpu::SourceRelease::SrcA>(replay_buf_len);
                }
                else
                {
                    hal_lib::no_mop_run_tile_dynamic<math_fidelity, fallback_mod, hal::fpu::SourceRelease::SrcB>(replay_buf_len);
                }
            }
            else
            {
                hal_lib::no_mop_run_tile_dynamic<math_fidelity, fallback_mod, hal::fpu::SourceRelease::Both>(replay_buf_len);
            }
        }
    }
    if constexpr (high_fidelity)
    {
        hal_lib::addr_mod::restore_addr_mod6();
    }
}

/**
 * @brief Compile-time specialized Blackhole no-MOP matmul init driven by @ref ckernel::MatmulConfig.
 *
 * Resolves tile geometry, replay buffer length, effective fidelity phases (HiFi3/4 elision floored at HiFi2),
 * in1 32x16 4-group DEST alternation, and ADDR_MOD_3 linear-dest stride at compile time.
 */
template <ckernel::MatmulConfig Cfg>
inline void _llk_math_matmul_init_no_mop_static_(const std::uint32_t runtime_transpose = 0)
{
    static_assert(Cfg.throttle == 0, "Static no-MOP matmul specializes THROTTLE_LEVEL == 0");
    static_assert(Cfg.ct_dim > 0 && Cfg.rt_dim > 0, "Static no-MOP matmul requires static ct_dim > 0 and rt_dim > 0");
    constexpr auto S = ckernel::select_bh_matmul_strategy<Cfg>();

    const bool transpose                  = Cfg.runtime_transpose ? (runtime_transpose != 0) : Cfg.transpose;
    constexpr std::uint32_t in0_r         = Cfg.in0_shape.total_row_dim();
    constexpr std::uint32_t in0_c         = Cfg.in0_shape.total_col_dim();
    constexpr std::uint32_t in1_r         = Cfg.in1_shape.total_row_dim();
    constexpr std::uint32_t in1_c         = Cfg.in1_shape.total_col_dim();
    constexpr bool partial_face           = Cfg.in0_shape.face_r_dim < FACE_R_DIM;
    constexpr std::uint32_t linear_stride = matmul_no_mop_linear_dst_stride<S.use_in1_alt>(Cfg.ct_dim, Cfg.rt_dim, in0_r, in0_c, in1_r, in1_c);

    matmul_configure_addrmod_no_mop<Cfg.fidelity, 0 /*THROTTLE_LEVEL*/, S.use_in1_alt, false /*WriteBias*/>(
        transpose, in0_r, in0_c, in1_r, in1_c, partial_face, linear_stride);
    matmul_configure_mop_custom<Cfg.fidelity, S.use_in1_alt>(Cfg.ct_dim, Cfg.rt_dim, in0_r, in0_c, in1_r, in1_c, partial_face);
    hal_lib::reset_counters_abd_f();
    math::_configure_default_zero_flag_state_();
}

/**
 * @brief Compile-time specialized Blackhole no-MOP matmul reinit (restores addrmods + counters without re-recording replay).
 */
template <ckernel::MatmulConfig Cfg>
inline void _llk_math_matmul_reinit_no_mop_static_(const std::uint32_t runtime_transpose = 0)
{
    static_assert(Cfg.throttle == 0, "Static no-MOP matmul specializes THROTTLE_LEVEL == 0");
    static_assert(Cfg.ct_dim > 0 && Cfg.rt_dim > 0, "Static no-MOP matmul requires static ct_dim > 0 and rt_dim > 0");
    constexpr auto S = ckernel::select_bh_matmul_strategy<Cfg>();

    const bool transpose                  = Cfg.runtime_transpose ? (runtime_transpose != 0) : Cfg.transpose;
    constexpr std::uint32_t in0_r         = Cfg.in0_shape.total_row_dim();
    constexpr std::uint32_t in0_c         = Cfg.in0_shape.total_col_dim();
    constexpr std::uint32_t in1_r         = Cfg.in1_shape.total_row_dim();
    constexpr std::uint32_t in1_c         = Cfg.in1_shape.total_col_dim();
    constexpr bool partial_face           = Cfg.in0_shape.face_r_dim < FACE_R_DIM;
    constexpr std::uint32_t linear_stride = matmul_no_mop_linear_dst_stride<S.use_in1_alt>(Cfg.ct_dim, Cfg.rt_dim, in0_r, in0_c, in1_r, in1_c);

    matmul_configure_addrmod_no_mop<Cfg.fidelity, 0 /*THROTTLE_LEVEL*/, S.use_in1_alt, false /*WriteBias*/>(
        transpose, in0_r, in0_c, in1_r, in1_c, partial_face, linear_stride);
    hal_lib::reset_counters_abd_f();
}

/**
 * @brief Compile-time specialized Blackhole no-MOP matmul execute with built-in @p k_steps accumulation.
 *
 * Uses compile-time immediate @c TT_OP_REPLAY lengths, compile-time HiFi3/4 phase elision, ADDR_MOD_3 linear-dest
 * stepping, and hoists @c set_dst_write_addr outside the entire @p k_steps loop for 1x1, reuse_a, and ct==1 shapes.
 */
template <ckernel::MatmulConfig Cfg>
inline void _llk_math_matmul_no_mop_static_(const std::uint32_t dst_index, const std::uint32_t k_steps = 1)
{
    static_assert(Cfg.throttle == 0, "Static no-MOP matmul specializes THROTTLE_LEVEL == 0");
    static_assert(Cfg.ct_dim > 0 && Cfg.rt_dim > 0, "Static no-MOP matmul requires static ct_dim > 0 and rt_dim > 0");
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "no-MOP matmul static: Src zero flag does not hold the operand-driven value; denormal Src results will differ");

    constexpr auto S                      = ckernel::select_bh_matmul_strategy<Cfg>();
    constexpr std::uint32_t in0_r         = Cfg.in0_shape.total_row_dim();
    constexpr std::uint32_t in0_c         = Cfg.in0_shape.total_col_dim();
    constexpr std::uint32_t in1_r         = Cfg.in1_shape.total_row_dim();
    constexpr std::uint32_t in1_c         = Cfg.in1_shape.total_col_dim();
    constexpr bool partial_face           = Cfg.in0_shape.face_r_dim < FACE_R_DIM;
    constexpr std::uint32_t replay_len    = matmul_no_mop_replay_len(in0_r, in0_c, in1_r, in1_c, partial_face);
    constexpr std::uint32_t linear_stride = matmul_no_mop_linear_dst_stride<S.use_in1_alt>(Cfg.ct_dim, Cfg.rt_dim, in0_r, in0_c, in1_r, in1_c);
    constexpr bool high_fidelity          = (S.effective_phases > 1u);

    if constexpr (S.is_1x1)
    {
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
        if constexpr (high_fidelity)
        {
            constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity, false /*WriteBias*/>();
        }
        for (std::uint32_t k = 0; k < k_steps; ++k)
        {
            constexpr hal::AddressModifier final_mod = high_fidelity ? hal::AddressModifier::AddrMod6 : hal::AddressModifier::AddrMod5;
            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, final_mod, hal::fpu::SourceRelease::Both>();
        }
        if constexpr (high_fidelity)
        {
            hal_lib::addr_mod::restore_addr_mod6();
        }
        return;
    }

    if constexpr (linear_stride != 0u)
    {
        constexpr std::uint32_t fidelity_clr = high_fidelity ? 1u : 0u;
        constexpr hal_lib::addr_mod::Math rewind_src_dest_step_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.incr = linear_stride, .cr = 1}, .fidelity = {.clr = fidelity_clr}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_src_dest_step_reset_fidelity, false /*WriteBias*/>();

        if constexpr (S.reuse_a)
        {
            // Entire block is contiguous and ends with dest_cr == 0, so set_dst_write_addr hoists outside k_steps!
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
            for (std::uint32_t k = 0; k < k_steps; ++k)
            {
                if constexpr (S.t_dim == 1u)
                {
                    for (std::uint32_t rut = 0; rut + 1u < S.rut_dim; ++rut)
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA>();
                    }
                    if constexpr (high_fidelity)
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                        hal_lib::clear_dst_reg_addr();
                    }
                    else
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>();
                    }
                }
                else
                {
                    for (std::uint32_t t = 0; t < S.t_dim; ++t)
                    {
                        for (std::uint32_t rut = 0; rut + 1u < S.rut_dim; ++rut)
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA>();
                        }
                        if (t + 1u < S.t_dim)
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                        }
                        else
                        {
                            if constexpr (high_fidelity)
                            {
                                hal_lib::
                                    no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                                hal_lib::clear_dst_reg_addr();
                            }
                            else
                            {
                                hal_lib::
                                    no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>();
                            }
                        }
                    }
                }
            }
        }
        else
        {
            if constexpr (S.t_dim == 1u)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
                for (std::uint32_t k = 0; k < k_steps; ++k)
                {
                    for (std::uint32_t rut = 0; rut + 1u < S.rut_dim; ++rut)
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB>();
                    }
                    if constexpr (high_fidelity)
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                        hal_lib::clear_dst_reg_addr();
                    }
                    else
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>();
                    }
                }
            }
            else
            {
                for (std::uint32_t k = 0; k < k_steps; ++k)
                {
                    for (std::uint32_t t = 0; t < S.t_dim; ++t)
                    {
                        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + t);
                        for (std::uint32_t rut = 0; rut + 1u < S.rut_dim; ++rut)
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB>();
                        }
                        if constexpr (high_fidelity)
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                            hal_lib::clear_dst_reg_addr();
                        }
                        else
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>();
                        }
                    }
                }
            }
        }
        hal_lib::addr_mod::restore_addr_mod6();
        return;
    }

    // Non-linear static fallback
    constexpr hal::fpu::SourceRelease per_tile_rel = S.reuse_a ? hal::fpu::SourceRelease::SrcA : hal::fpu::SourceRelease::SrcB;
    constexpr hal::AddressModifier fallback_mod    = high_fidelity ? hal::AddressModifier::AddrMod6 : hal::AddressModifier::AddrMod5;
    if constexpr (high_fidelity)
    {
        constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity, false /*WriteBias*/>();
    }
    for (std::uint32_t k = 0; k < k_steps; ++k)
    {
        for (std::uint32_t t = 0; t < S.t_dim; ++t)
        {
            for (std::uint32_t rut = 0; rut < S.rut_dim; ++rut)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(
                    dst_index + (S.reuse_a ? Cfg.ct_dim * t + rut : t + rut * Cfg.ct_dim));
                if (rut + 1u < S.rut_dim)
                {
                    hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, fallback_mod, per_tile_rel>();
                }
                else
                {
                    hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, fallback_mod, hal::fpu::SourceRelease::Both>();
                }
            }
        }
    }
    if constexpr (high_fidelity)
    {
        hal_lib::addr_mod::restore_addr_mod6();
    }
}
