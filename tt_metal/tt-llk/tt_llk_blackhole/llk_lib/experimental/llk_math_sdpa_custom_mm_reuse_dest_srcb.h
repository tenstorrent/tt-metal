// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"

using namespace ckernel;

// Helpers shared by the four SDPA math headers. The block is identical in each of them; the guard keeps a translation
// unit that includes several to one definition.
#ifndef HAL_PORT_SDPA_ADDR_MOD_DEFINED_
#define HAL_PORT_SDPA_ADDR_MOD_DEFINED_

namespace hal_lib
{

inline void sdpa_post_fpu_sfpu()
{
    namespace sync = hal::sync;
    static_assert(ckernel::semaphore::FPU_SFPU == 0, "FPU_SFPU is semaphore 0");
    sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::MathIdle>();
    sync::semaphore::post<sync::Semaphore::S0>();
}

// The SDPA preambles' optional dest clear.
template <DstSync DST, bool IS_FP32_MATH_DEST_EN>
inline void sdpa_clear_dest()
{
    namespace tr                  = hal::tensix_registers;
    constexpr tr::DestWidth width = IS_FP32_MATH_DEST_EN ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16;
    if constexpr (DST == DstSync::SyncFull)
    {
        tr::Dst
            .mark_invalid<tr::DstMarkInvalid {.scope = tr::ZeroScope::All, .index = 0, .width = width, .address_modifier = hal::AddressModifier::AddrMod1}>();
    }
    else
    {
        static_assert(DST == DstSync::SyncHalf);
        tr::Dst.mark_invalid(tr::DstMarkInvalid {
            .scope = tr::ZeroScope::Half, .index = ckernel::dest_offset_id, .width = width, .address_modifier = hal::AddressModifier::AddrMod1});
    }
}

} // namespace hal_lib
#endif // HAL_PORT_SDPA_ADDR_MOD_DEFINED_

namespace hal_lib
{
inline constexpr hal::replay::BufferRange sdpa_custom_mm_reuse_dest_srcb_replay {ckernel::math::replay_buf_offset, 4};

template <hal::fpu::SourceRelease Release, hal::AddressModifier AddrMod>
inline constexpr hal::fpu::Matmul sdpa_reuse_mvmul {
    .broadcast = hal::fpu::SrcBRowBroadcast::None, .address_modifier = AddrMod, .dest_row_offset = 0, .release = Release};

// Dest rows Row..Row+3 -> SrcB rows Row..Row+3.
template <std::uint32_t Row>
inline constexpr hal::move::Transfer<hal::move::Dst, hal::move::SrcB> sdpa_reuse_d2b {
    .from_row = Row, .to_row = hal::move::face(0).row(Row), .number_of_rows = hal::move::rows::Four, .address_modifier = hal::AddressModifier::AddrMod2};
} // namespace hal_lib

// sdpa_custom_mm_reuse_dest_srcb
// Custom matmul that uses MOP to loop both srcA and srcB along inner dim. Output height
// and width should be single tile with tile shape [1, 32]. Further work will uplift the
// custom mm to support for tiles along the width.
template <MathFidelity math_fidelity>
inline void sdpa_custom_mm_reuse_dest_srcb_configure_addrmod(
    [[maybe_unused]] const bool transpose,
    [[maybe_unused]] const std::uint32_t kt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    namespace addr_mod = hal_lib::addr_mod;
    constexpr addr_mod::Math next_width_face {.srca = {.incr = 16}, .dest = {.incr = 8}};
    addr_mod::set<hal::AddressModifier::AddrMod0, next_width_face>();
    // Next face in the inner (K) dim; Dest returns to the tile base
    constexpr addr_mod::Math next_inner_face {.srca = {.incr = 16}, .srcb = {.incr = 8}, .dest = {.cr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod1, next_inner_face>();
    constexpr addr_mod::Math hold {};
    addr_mod::set<hal::AddressModifier::AddrMod2, hold>();
    constexpr addr_mod::Math next_output_tile {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = 8, .c2cr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod3, next_output_tile>();
}

template <MathFidelity math_fidelity>
inline void sdpa_custom_mm_reuse_dest_srcb_configure_mop(
    [[maybe_unused]] bool transpose,
    [[maybe_unused]] const std::uint32_t kt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    namespace fpu = hal::fpu;
    // Select MOV instruction count based on output tile height (in0_tile_r_dim)
    // m=1/4: 4 MOVs (MOV_4_ROWS), m=8: no tail reduction
    // Replay buffer size: m=8: 8 MVMULs, m=1/4: 8 MVMULs + 4 MOVs + 2 ELWADDs = 14
    // Finalization length (starting from offset 4):
    // m=8: 4 instructions (4 MVMULs), m=1/4: 10 instructions (4 MVMULs + 4 MOVs + 2 ELWADDs)
    // sdpa_custom_mm_reuse_dest_srcb::finalization_len = (in0_tile_r_dim == 8) ? 4 : 10;

    // load_replay_buf(replay_buf_offset, 4, ...): record only.
    hal::replay::record<hal_lib::sdpa_custom_mm_reuse_dest_srcb_replay>(
        []
        {
            fpu::MatrixUnit.matmul<hal_lib::sdpa_reuse_mvmul<fpu::SourceRelease::None, hal::AddressModifier::AddrMod0>>(); // 0
            fpu::MatrixUnit.matmul<hal_lib::sdpa_reuse_mvmul<fpu::SourceRelease::None, hal::AddressModifier::AddrMod1>>(); // 16
            fpu::MatrixUnit.matmul<hal_lib::sdpa_reuse_mvmul<fpu::SourceRelease::None, hal::AddressModifier::AddrMod0>>(); // 0 (32)
            fpu::MatrixUnit.matmul<hal_lib::sdpa_reuse_mvmul<fpu::SourceRelease::SrcA, hal::AddressModifier::AddrMod3>>(); // 16 (48)
        });
}

template <MathFidelity math_fidelity>
inline void _llk_math_sdpa_custom_mm_reuse_dest_srcb_init_(
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false,
    const std::uint32_t transpose      = 0,
    const std::uint32_t kt_dim         = 1)
{
    sdpa_custom_mm_reuse_dest_srcb_configure_addrmod<math_fidelity>(
        transpose, kt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

    sdpa_custom_mm_reuse_dest_srcb_configure_mop<math_fidelity>(
        transpose > 0, kt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

    // math::reset_counters(p_setrwc::SET_ABD_F);
}

// Simplified implementation: NUM_FIDELITY_PHASES = 0 (no high fidelity mode)
// Runtime parameter signal_output:
//   false (default): Full sdpa_custom_mm_reuse_dest_srcb - MVMULs for all K tiles + finalization
//   true: Partial K accumulation - MVMULs only, NO finalization (for intermediate K subblocks)
template <std::uint32_t output_granularity, std::uint32_t input_granularity = 1>
inline void _llk_math_sdpa_custom_mm_reuse_dest_srcb_(
    std::uint32_t src_index,
    std::uint32_t dst_index,
    [[maybe_unused]] const bool transpose = false,
    const std::uint32_t kt_dim            = 1,
    const std::uint32_t nt_dim            = 1,
    bool signal_output                    = false)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;
    namespace move = hal::move;
    namespace rwc  = hal::counters::rwc;

    static_assert(output_granularity >= 1, "output_granularity must be >= 1");
    static_assert(input_granularity >= 1, "input_granularity must be >= 1");
    // SFPU_FPU = ckernel::semaphore::UNPACK_MATH_DONE
    constexpr sync::Semaphore SFPU_FPU = static_cast<sync::Semaphore>(ckernel::semaphore::UNPACK_MATH_DONE);
    std::uint32_t dest_buffer_base     = get_dest_buffer_base();
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle | sync::StallCondition::MathIdle | sync::StallCondition::SrcBValid>();
    for (std::uint32_t i = 0; i < kt_dim; i++)
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(src_index + i * 8 * 2 + dest_buffer_base);
        // math::reset_counters(p_setrwc::SET_ABD_F)
        hal_lib::reset_counters_abd_f();
        if (i % input_granularity == 0)
        {
            // t6_semaphore_wait_on_zero<p_stall::STALL_MATH>(SFPU_FPU)
            sync::wait::semaphore<sync::StallTarget::Math, sync::SemaphoreCondition::WhileZero, SFPU_FPU>();
        }
        hal::fpu::MatrixUnit.transfer<hal_lib::sdpa_reuse_d2b<0>>();
        hal::fpu::MatrixUnit.transfer<hal_lib::sdpa_reuse_d2b<4>>();
        hal::fpu::MatrixUnit.transfer<hal_lib::sdpa_reuse_d2b<8>>();
        hal::fpu::MatrixUnit.transfer<hal_lib::sdpa_reuse_d2b<12>>();
        if (i % input_granularity == input_granularity - 1 || i == kt_dim - 1)
        {
            // t6_semaphore_get<p_stall::MATH>(SFPU_FPU)
            sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::MathIdle>();
            sync::semaphore::get<SFPU_FPU>();
        }
        cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(dst_index + dest_buffer_base);
        if (signal_output && i == kt_dim - 1)
        {
            LLK_ASSERT(nt_dim % output_granularity == 0, "nt_dim must be divisible by output_granularity for FPU->SFPU output signal counts to balance");
            for (std::uint32_t j = 0; j < nt_dim / output_granularity; j++)
            {
                for (std::uint32_t g = 0; g < output_granularity; g++)
                {
                    hal::replay::run<hal_lib::sdpa_custom_mm_reuse_dest_srcb_replay>();
                }
                hal_lib::sdpa_post_fpu_sfpu();
            }
        }
        else
        {
            for (std::uint32_t j = 0; j < nt_dim; j++)
            {
                hal::replay::run<hal_lib::sdpa_custom_mm_reuse_dest_srcb_replay>();
            }
        }
    }
    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::B}>();
}
