// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"

using namespace ckernel;
using namespace ckernel::math;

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

template <bool transpose>
inline void sdpa_custom_mm_configure_addrmod()
{
    namespace addr_mod                           = hal_lib::addr_mod;
    constexpr std::uint32_t face_r_dim           = 8;
    constexpr std::uint8_t ADDR_MOD_0_SRCA_INCR  = transpose ? 32 : 16;
    constexpr std::uint8_t ADDR_MOD_1_SRCA_INCR  = transpose ? (64 - 16) : 16;
    constexpr std::uint16_t ADDR_MOD_1_DEST_INCR = (1024 - face_r_dim);
    constexpr std::uint8_t ADDR_MOD_2_DEST_INCR  = 2 * face_r_dim;

    constexpr addr_mod::Math next_width_face {.srca = {.incr = ADDR_MOD_0_SRCA_INCR}, .dest = {.incr = face_r_dim}};
    addr_mod::set<hal::AddressModifier::AddrMod0, next_width_face>();
    constexpr addr_mod::Math next_inner_face {.srca = {.incr = ADDR_MOD_1_SRCA_INCR}, .srcb = {.incr = 16}, .dest = {.incr = ADDR_MOD_1_DEST_INCR}};
    addr_mod::set<hal::AddressModifier::AddrMod1, next_inner_face>();
    constexpr addr_mod::Math next_width_tile {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = ADDR_MOD_2_DEST_INCR, .cr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod2, next_width_tile>();
    constexpr addr_mod::Math next_inner_dim {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod3, next_inner_dim>();
    constexpr addr_mod::Math next_srcb_row_step_dest {.srcb = {.incr = 1}, .dest = {.incr = 8}};
    addr_mod::set<hal::AddressModifier::AddrMod4, next_srcb_row_step_dest>();
}

namespace hal_lib
{
template <hal::fpu::SourceRelease Release, hal::AddressModifier AddrMod>
inline constexpr hal::fpu::Matmul sdpa_custom_mm_mvmul {
    .broadcast = hal::fpu::SrcBRowBroadcast::None, .address_modifier = AddrMod, .dest_row_offset = 0, .release = Release};

inline constexpr hal::replay::BufferRange sdpa_custom_mm_replay {ckernel::math::replay_buf_offset, 3};
} // namespace hal_lib

inline void sdpa_custom_mm_configure_mop(const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim)
{
    namespace fpu = hal::fpu;

    // load_replay_buf(replay_buf_offset, 3, ...): record only.
    hal::replay::record<hal_lib::sdpa_custom_mm_replay>(
        []
        {
            fpu::MatrixUnit.matmul<hal_lib::sdpa_custom_mm_mvmul<fpu::SourceRelease::None, hal::AddressModifier::AddrMod0>>(); // 0
            fpu::MatrixUnit.matmul<hal_lib::sdpa_custom_mm_mvmul<fpu::SourceRelease::None, hal::AddressModifier::AddrMod1>>(); // 16
            fpu::MatrixUnit.matmul<hal_lib::sdpa_custom_mm_mvmul<fpu::SourceRelease::None, hal::AddressModifier::AddrMod0>>(); // 0
        });

    constexpr std::uint32_t mvmul_base = hal::replay::get_operation<hal_lib::sdpa_custom_mm_replay>();
    constexpr std::uint32_t mvmul_end_tile =
        fpu::MatrixUnit.operation().matmul<hal_lib::sdpa_custom_mm_mvmul<fpu::SourceRelease::SrcA, hal::AddressModifier::AddrMod2>>();
    constexpr std::uint32_t mvmul_end_block =
        fpu::MatrixUnit.operation().matmul<hal_lib::sdpa_custom_mm_mvmul<fpu::SourceRelease::Both, hal::AddressModifier::AddrMod3>>();

    // With an outer count of 1 the expander never issues the last_inner op, which the HAL therefore does not patch (it
    // keeps mvmul_end_tile in that unread word).
    hal::mop::program(hal::mop::loop(1, hal::mop::loop(ct_dim, mvmul_base, mvmul_end_tile)).patch(hal::mop::last_outer, mvmul_end_block));
}

/**
 * @brief Configure the math thread for sdpa_custom_mm: programs address mods and the MVMUL MOP.
 *
 * @tparam transpose: Transpose in1 faces during the multiply.
 * @param operandB_face_r_dim: Face row count of in0 (SrcB), one of {1, 2, 4, 8}; currently unused (the
 *        address mods are fixed), kept for symmetry with @ref _llk_unpack_AB_custom_mm_init_.
 * @param ct_dim: Number of output column tiles.
 * @note Establishes the operand-driven default Src zero-substitution state, which @ref _llk_math_sdpa_custom_mm_
 *       asserts under LLK asserts. Re-run this init after any math op that leaves the flag at keep (a copy init does).
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_custom_mm_init_.
 */
template <bool transpose = false>
inline void _llk_math_sdpa_custom_mm_init_(const std::uint32_t operandB_face_r_dim, const std::uint32_t ct_dim = 1)
{
    sdpa_custom_mm_configure_addrmod<transpose>();
    sdpa_custom_mm_configure_mop(operandB_face_r_dim, ct_dim);

    // math::reset_counters(p_setrwc::SET_ABD_F)
    hal_lib::reset_counters_abd_f();

    // A preceding datacopy leaves the Src zero flag at keep; MVMUL needs the operand-driven value.
    ckernel::math::_configure_default_zero_flag_state_();
}

inline void _llk_math_sdpa_custom_mm_mask_dest_(const std::uint32_t dst_index, const std::uint32_t ct_dim, bool mask_chunk = false)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;
    namespace move = hal::move;
    namespace rwc  = hal::counters::rwc;
    namespace tr   = hal::tensix_registers;

    // Zero Dest
    std::uint32_t dst_offset = dst_index + get_dest_buffer_base();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(dst_offset);
    if (mask_chunk)
    {
        sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SrcBValid>();
        // Zero Dest
        for (std::uint32_t i = 0; i < ct_dim * 2; i++)
        {
            hal::fpu::MatrixUnit.transfer<move::Transfer<move::SrcB, move::Dst> {
                .from_row         = hal::move::face(0).row(0),
                .to_row           = 0,
                .number_of_rows   = move::rows::Eight,
                .broadcast        = move::Broadcast::Row,
                .address_modifier = hal::AddressModifier::AddrMod4}>();
        }
        rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::B}>();
    }
    else
    {
        // Zero Dest
        // ZEROACC auto-detects the DEST bank, so its tile index must be bank-relative (dst_index, not
        // dst_offset which already includes the bank base -> would double-count the bank on bank 1).
        std::uint32_t dst_face = dst_index / 16;
        // A tile is 2 faces of 8x16, so clearing 16 rows per tile is equivalent to clearing the tile
        for (std::uint32_t i = 0; i < ct_dim; i++)
        {
            tr::Dst.mark_invalid(tr::DstMarkInvalid {.scope = tr::ZeroScope::Face, .index = dst_face, .address_modifier = hal::AddressModifier::AddrMod7});
            dst_face++;
        }
    }
}

// Call _llk_math_sdpa_custom_mm_init_ first; re-run it after any op that leaves the Src zero flag at keep.
template <std::uint32_t signal_granularity = 1>
inline void _llk_math_sdpa_custom_mm_(
    const std::uint32_t operandB_face_r_dim,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim = 1,
    const bool mask_chunk      = false)
{
    namespace fpu = hal::fpu;

    static_assert(signal_granularity >= 1, "signal_granularity must be >= 1");
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "sdpa_custom_mm: Src zero-substitution flag does not hold the operand-driven value; an op between the init and "
        "this call left it at keep, so denormal Src operands would not be flushed");
    LLK_ASSERT(ct_dim % signal_granularity == 0, "ct_dim must be divisible by signal_granularity for FPU->SFPU signal counts to balance");
    // dst offset initialized by _llk_math_sdpa_custom_mm_mask_dest_
    _llk_math_sdpa_custom_mm_mask_dest_(dst_index, ct_dim, mask_chunk);

    for (std::uint32_t i = 0; i < kt_dim - 1; i++)
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }
    if (signal_granularity == ct_dim)
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        hal_lib::sdpa_post_fpu_sfpu();
    }
    else
    {
        for (std::uint32_t i = 0; i < ct_dim - 1; i++)
        {
            hal::replay::run<hal_lib::sdpa_custom_mm_replay>();
            fpu::MatrixUnit.matmul<hal_lib::sdpa_custom_mm_mvmul<fpu::SourceRelease::SrcA, hal::AddressModifier::AddrMod2>>();
            if (i % signal_granularity == signal_granularity - 1)
            {
                hal_lib::sdpa_post_fpu_sfpu();
            }
        }
        hal::replay::run<hal_lib::sdpa_custom_mm_replay>();
        fpu::MatrixUnit.matmul<hal_lib::sdpa_custom_mm_mvmul<fpu::SourceRelease::Both, hal::AddressModifier::AddrMod3>>();
        hal_lib::sdpa_post_fpu_sfpu();
    }
}
