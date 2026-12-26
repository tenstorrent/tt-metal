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

template <MathFidelity math_fidelity, int THROTTLE_LEVEL>
inline void matmul_configure_addrmod_no_mop(
    const bool transpose,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    static_assert(THROTTLE_LEVEL >= 0 && THROTTLE_LEVEL <= 5, "THROTTLE_LEVEL must be in range [0, 5]");

    // For 16x32 tiny tiles (or any non-full-tile geometry) delegate to the tile-shape-aware regular
    // matmul address-modifier programming. That path programs the SrcB cr-reset / reduced increments
    // so the fixed no-mop replay stays confined to the tile's actual face-rows (mirrors the WH no-mop
    // path, which likewise delegates to matmul_configure_addrmod). The hardcoded full-32x32 addrmods
    // below are retained unchanged for the common full-tile case.
    const bool is_full_tile =
        (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM) && !partial_face;
    if (!is_full_tile)
    {
        matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*ROW_MOP*/>(
            transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        return;
    }

    constexpr bool high_fidelity     = math_fidelity != MathFidelity::LoFi;
    constexpr int fidelity_increment = high_fidelity ? 1 : 0;

    // MVMUL does D = B*A

    // Inner Loop --> 32/8 = 4 times for the full 32x16 face
    // DEST -- 8 rows are calculated each time
    // SRCB -- 8 rows are needed
    // SRCA -- full 16x16 gets used -- hardware will pair cols of A with rows of B
    // D[8,16] = B[8,16] * A[16,16]
    constexpr hal_lib::addr_mod::Math step_srcb_dest_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, step_srcb_dest_rows>();

    // reset all, increment fidelity if we have more fidelity phases
    constexpr hal_lib::addr_mod::Math rewind_all_next_fidelity {
        .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = fidelity_increment}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod5, rewind_all_next_fidelity>();

    if (transpose)
    {
        constexpr hal_lib::addr_mod::Math next_srca_face_transposed_rewind_srcb {.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_transposed_rewind_srcb>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Math next_srca_face_rewind_srcb {.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_rewind_srcb>();
    }

    constexpr hal_lib::addr_mod::Math rewind_srca_next_srcb_half {.srca = {.cr = 1}, .srcb = {.incr = 32, .cr = 1}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, rewind_srca_next_srcb_half>();

    if (transpose)
    {
        constexpr hal_lib::addr_mod::Math wrap_srcb_transposed {.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, wrap_srcb_transposed>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Math wrap_srcb {.srca = {.incr = 32, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, wrap_srcb>();
    }

    if constexpr (THROTTLE_LEVEL == 0)
    {
        // Full tiles only here: the order matmul_configure_mop also records, so a reinit after either init fits
        matmul_configure_low_power_addrmod(transpose);
    }
}

template <MathFidelity math_fidelity = MathFidelity::LoFi, int THROTTLE_LEVEL = 0>
inline void matmul_configure_addrmod_reinit(
    const bool transpose               = false,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    // Reinit must restore the address-modifier contract used by replay. For tiny tiles this
    // re-establishes the shape-aware addrmods (see matmul_configure_addrmod_no_mop); for full tiles
    // it restores the hardcoded 32x32 addrmods. transpose affects ADDR_MOD_1/4, fidelity uses ADDR_MOD_5
    // (slot 6 is the throttled-execute counter reset, programmed in the execute itself).
    matmul_configure_addrmod_no_mop<math_fidelity, THROTTLE_LEVEL>(transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
}

// Number of MVMULs (including the trailing fidelity/clear op) in the no-mop replay image for the given
// operand geometry. Mirrors the replay_buf_len formula in the regular matmul_configure_mop so the tiny
// (16x32 / 32x16) face-row-confined sequences record and replay the correct length.
inline std::uint32_t matmul_no_mop_replay_len(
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

template <MathFidelity math_fidelity>
inline void matmul_configure_mop_custom(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    // in0 - loaded to SrcB
    // in1 - loaded to SrcA
    // Unpacker will always load faces in f0,f1,f2,f3 order
    // if in1 is transposed then faces 1&2 need to be swapped during read
    // by changing address increment amount via addr_mods
    // Col major layout in dest only impacts destination address increment
    // if col major layout faces are ordered as f0,f2,f1,f3
    //
    // 16x32 / 32x16 tiny tiles record a shorter, face-row-confined MVMUL sequence (identical to the proven
    // regular matmul_configure_mop) so the replay never marches SrcB into non-existent faces; full 32x32
    // tiles keep the original 16-MVMUL 4-face walk. The no-mop path drives this via direct TT_REPLAY.

    constexpr bool high_fidelity = math_fidelity != MathFidelity::LoFi;

    const bool reuse_a = ct_dim >= rt_dim;

    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);

    const std::uint32_t replay_buf_len = matmul_no_mop_replay_len(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

    // Fewer source bit toggles for full tiles; the MOP matmul records the same order
    const bool low_power = matmul_low_power_order(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

    hal::replay::record(
        hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len},
        // Lambda function to load reply buffer
        [high_fidelity, reuse_a, partial_face, is_in1_32x16, is_in0_16x32, is_in0_32x16, is_in1_16x32, low_power]
        {
            if (low_power)
            {
                matmul_low_power_mvmuls();
            }
            else if (is_in1_32x16)
            {
                if (is_in0_16x32)
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0 // srca+=16,  srcb+=8,  dest=0
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A1 // srca=srca, srcb+=8,  dest=+8, bias=1
                }
                else
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0 // srca+=16,  srcb+=8,  dest=0
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A1 // srca=srca, srcb+=8,  dest=+8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B1A1 // srca=0,    srcb+=8,  dest=16 (addr_mod_4), bias=0

                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A0 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B2A0 // srca+=16,  srcb+=8,  dest=16
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A1 // srca=srca, srcb+=8,  dest+=8
                }
            }
            else if (is_in0_16x32 || is_in0_32x16)
            {
                if (partial_face)
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A0 // srca+=16,  srcb=0,   dest=+16
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B0A1 // srca+=16,  srcb+=16, dest=0 (addr_mod_4), bias=0
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B1A2 // srca+=16,  srcb=0,   dest=+16
                }
                else
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A0 // srca+=16,  srcb=0,   dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A1 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B0A1 // srca+=16/=0, srcb=16, dest=0/+=8 (addr_mod_4) // srca=0 dest+=8 if
                                                                             // in0_32x16
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A2 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B1A2 // srca+=16,  srcb=16,  dest+=8/24 // dest+=24 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A3 // srca=srca, srcb+=8,  dest+=8
                }
            }
            else
            {
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0 // srca+=16/32, srcb=0, dest+=8  // srca+=32 if transposed
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A1 // srca=srca, srcb+=8,  dest+=8  // A1 -> A2 if transposed
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A1 // srca=0,    srcb=32,  dest+=8  // A1 -> A2 if transposed

                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A0 // srca=srca, srcb+=8,  dest+=8
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B2A0 // srca+=16/32, srcb=0, dest+=8 // srca+=32 if transposed
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A1 // srca=srca, srcb+=8,  dest+=8 // A1 -> A2 if transposed
                if (!is_in1_16x32)
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B2A1 // srca=32/16,srcb=16,  dest=0 (addr_mod_4) // A1 -> A2 && srca=16 if
                                                                             // transposed

                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A2 // srca=srca, srcb+=8,  dest+=8 // A2 -> A1 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B1A2 // srca+=16,  srcb=16,  dest+=8 // A2 -> A1 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A3 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B1A3 // srca=32,   srcb=48,  dest+=8

                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A2 // srca=srca, srcb+=8,  dest+=8 // A2 -> A1 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B3A2 // srca+=16,  srcb=0,   dest+=8 // A2 -> A1 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A3 // srca=srca, srcb+=8,  dest+=8
                }
            }

            if constexpr (high_fidelity)
            {
                // reset srca/srcb/dest, increment phase (addr_mod_5)
                if (low_power)
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::None, MATMUL_LOW_POWER_LAST_DEST_ROW>();
                }
                else
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>();
                }
            }
            else
            {
                if (reuse_a)
                {
                    // reset srca/srcb/dest, increment phase (addr_mod_5), release the source
                    if (low_power)
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcA, MATMUL_LOW_POWER_LAST_DEST_ROW>();
                    }
                    else
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcA>();
                    }
                }
                else
                {
                    // reset srca/srcb/dest, increment phase (addr_mod_5), release the source
                    if (low_power)
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcB, MATMUL_LOW_POWER_LAST_DEST_ROW>();
                    }
                    else
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcB>();
                    }
                }
            }
        });

    // MOP template programming removed - will use direct replay calls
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
    matmul_configure_addrmod_no_mop<math_fidelity, THROTTLE_LEVEL>(transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    if constexpr (THROTTLE_LEVEL > 0)
    {
        matmul_configure_mop_throttled_no_mop<THROTTLE_LEVEL>();
    }
    else
    {
        matmul_configure_mop_custom<math_fidelity>(ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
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
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity>();
    }

    const bool reuse_a                = ct_dim >= rt_dim;
    const std::uint32_t t_dim         = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t rut_dim       = reuse_a ? ct_dim : rt_dim; // reuse-dim
    constexpr int num_fidelity_phases = get_math_num_fidelity_phases(math_fidelity);
    constexpr bool high_fidelity      = math_fidelity != MathFidelity::LoFi;

    // Compute replay buffer length based on tile dimensions (same logic as in matmul_configure_mop_custom).
    // For 16x32 tiny tiles this is the shorter face-row-confined length (must match what was recorded at init).
    std::uint32_t replay_buf_len;
    if constexpr (THROTTLE_LEVEL > 0)
    {
        replay_buf_len = (THROTTLE_LEVEL > 3) ? (1 + THROTTLE_LEVEL * 2) : ((THROTTLE_LEVEL > 1) ? (3 + THROTTLE_LEVEL * 4) : 10);
    }
    else
    {
        replay_buf_len = matmul_no_mop_replay_len(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    }

    for (std::uint32_t t = 0; t < t_dim; t++)
    {
        for (std::uint32_t rut = 0; rut < rut_dim; rut++)
        {
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + (reuse_a ? ct_dim * t + rut : t + rut * ct_dim));

            if constexpr (THROTTLE_LEVEL > 0)
            {
                // Throttled execution
                if constexpr (THROTTLE_LEVEL > 3)
                {
                    // THROTTLE_LEVEL 4 or 5: outer_loops = 2
                    if constexpr (high_fidelity)
                    {
                        // outer loop for fidelity phases
                        for (std::uint32_t phase = 0; phase < num_fidelity_phases; phase++)
                        {
                            // inner loop (2 iterations for standard tiles)
                            for (std::uint32_t inner = 0; inner < 2; inner++)
                            {
                                hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len});
                                if (inner < 1)
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // inner loop continuation
                                }
                                else if (phase < num_fidelity_phases - 1)
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // last inner, not last outer
                                }
                                else
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>(); // last inner, last outer
                                }
                            }
                        }
                        // Final clear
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
                        // Not high fidelity, outer_loops = 2
                        for (std::uint32_t inner = 0; inner < 2; inner++)
                        {
                            hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len});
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
                            hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len});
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
                    // THROTTLE_LEVEL 1, 2, or 3
                    if constexpr (high_fidelity)
                    {
                        // outer loop is num_fidelity_phases
                        for (std::uint32_t phase = 0; phase < num_fidelity_phases; phase++)
                        {
                            for (std::uint32_t inner = 0; inner < 2; inner++)
                            {
                                hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len});
                                if (inner < 1)
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // inner loop continuation
                                }
                                else if (phase < num_fidelity_phases - 1)
                                {
                                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>(); // last inner, not last outer
                                }
                                else
                                {
                                    hal_lib::no_mop_mvmul_release<hal::AddressModifier::AddrMod6>(reuse_a); // last inner, last outer
                                }
                            }
                        }
                    }
                    else
                    {
                        // Not high fidelity, outer_loops = 1
                        for (std::uint32_t inner = 0; inner < 2; inner++)
                        {
                            hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len});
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
            }
            else
            {
                // Non-throttled execution - use replay
                if constexpr (high_fidelity)
                {
                    // Replay num_fidelity_phases times
                    for (std::uint32_t phase = 0; phase < num_fidelity_phases; phase++)
                    {
                        hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len});
                    }
                    // Final clear after all fidelity phases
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
                    // Just replay once
                    hal::replay::run(hal::replay::BufferRange {ckernel::math::replay_buf_offset, replay_buf_len});
                }
            }

            // Clear srcB or srcA at end of reuse (once per u block row)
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

    if constexpr (THROTTLE_LEVEL > 0)
    {
        // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
        hal_lib::addr_mod::restore_addr_mod6();
    }
}
