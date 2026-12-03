// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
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
#include "hal/mop.h"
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
template <EltwiseBinaryType eltwise_binary_type>
constexpr std::uint32_t sdpa_bcast_col_srca_elw(
    const hal::fpu::SourceRelease release, const hal::fpu::DestWriteMode dest_write, const hal::AddressModifier addr_mod)
{
    constexpr hal::fpu::EltwiseOperation operation = (eltwise_binary_type == EltwiseBinaryType::ELWADD)   ? hal::fpu::EltwiseOperation::Add
                                                     : (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ? hal::fpu::EltwiseOperation::Subtract
                                                                                                          : hal::fpu::EltwiseOperation::Multiply;
    return hal::fpu::MatrixUnit.operation().eltwise(hal::fpu::Eltwise {
        .operation        = operation,
        .broadcast        = hal::fpu::SrcBBroadcast::Column,
        .dest_write       = dest_write,
        .address_modifier = addr_mod,
        .dest_row_offset  = 0,
        .release          = release});
}

inline constexpr hal::replay::BufferRange sdpa_bcast_col_srca_d2a_replay {ckernel::math::replay_buf_offset, 2};

// Dst face 0, rows 0..7 -> SrcA face 0, rows 0..7: two four-row MOVD2A.
inline __attribute__((always_inline)) void sdpa_bcast_col_srca_d2a()
{
    hal_lib::move<hal::move::Span<hal::move::Dst, hal::move::SrcA> {
        .from_row         = hal::move::face(0).row(0),
        .to_row           = hal::move::face(0).row(0),
        .rows             = hal::move::rows::Eight,
        .address_modifier = hal::AddressModifier::AddrMod1}>();
}
} // namespace hal_lib

template <EltwiseBinaryType eltwise_binary_type, std::uint32_t num_tiles, MathFidelity math_fidelity>
inline void sdpa_bcast_col_srca_srcb_reuse_configure_mop(const std::uint32_t num_faces = 4, const std::uint32_t acc_to_dest = 0)
{
    namespace move = hal::move;

    LLK_ASSERT(num_faces == 2, "num_faces must be 2");
    LLK_ASSERT(acc_to_dest <= 1, "acc_to_dest is the one-bit dest-accumulate field");
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);

    // Scalar broadcast should not Clear B within a mop.  This is controlled outside of MOP.
    // load_replay_buf<NoExec>(replay_buf_offset, 2, ...): record only.
    hal::replay::record<hal_lib::sdpa_bcast_col_srca_d2a_replay>([] { hal_lib::sdpa_bcast_col_srca_d2a(); });

    constexpr std::uint32_t d2a_instr        = hal::replay::get_operation<hal_lib::sdpa_bcast_col_srca_d2a_replay>();
    const hal::fpu::DestWriteMode accumulate = acc_to_dest ? hal::fpu::DestWriteMode::Accumulate : hal::fpu::DestWriteMode::Overwrite;
    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        const std::uint32_t op =
            hal_lib::sdpa_bcast_col_srca_elw<eltwise_binary_type>(hal::fpu::SourceRelease::None, accumulate, hal::AddressModifier::AddrMod0);
        const std::uint32_t op_outer =
            hal_lib::sdpa_bcast_col_srca_elw<eltwise_binary_type>(hal::fpu::SourceRelease::None, accumulate, hal::AddressModifier::AddrMod2);
        hal::mop::program(hal::mop::loop(1, hal::mop::loop(num_faces, d2a_instr, op)).patch(hal::mop::last_outer, op_outer));
    }
    else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL)
    {
        const std::uint32_t op = hal_lib::sdpa_bcast_col_srca_elw<eltwise_binary_type>(
            hal::fpu::SourceRelease::None, hal::fpu::DestWriteMode::Overwrite, hal::AddressModifier::AddrMod0);
        const std::uint32_t op_inner = hal_lib::sdpa_bcast_col_srca_elw<eltwise_binary_type>(
            hal::fpu::SourceRelease::None, hal::fpu::DestWriteMode::Overwrite, hal::AddressModifier::AddrMod2);
        if constexpr (high_fidelity)
        {
            // num_faces == 2, so last_inner is issued.
            const std::uint32_t op_outer = hal_lib::sdpa_bcast_col_srca_elw<eltwise_binary_type>(
                hal::fpu::SourceRelease::None, hal::fpu::DestWriteMode::Overwrite, hal::AddressModifier::AddrMod3);
            hal::mop::program(hal::mop::loop(num_faces, d2a_instr, hal::mop::loop(to_underlying(math_fidelity), op))
                                  .patch(hal::mop::last_outer, op_outer)
                                  .patch(hal::mop::last_inner, op_inner));
        }
        else
        {
            hal::mop::program(hal::mop::loop(1, hal::mop::loop(num_faces, d2a_instr, op)).patch(hal::mop::last_outer, op_inner));
        }
    }
}

template <DstSync DST, bool IS_FP32_MATH_DEST_EN, bool clear_dest = false>
inline void _llk_math_sdpa_bcast_col_srca_srcb_reuse_preamble_(std::uint32_t isrc)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;
    namespace move = hal::move;
    // MOVD2B for a whole face assumes unpacker will set a dummy data_valid, so we want to wait on that
    sync::wait::stall<
        sync::StallTarget::Math,
        sync::StallCondition::SfpuIdle | sync::StallCondition::MathIdle | sync::StallCondition::SrcAValid | sync::StallCondition::SrcBValid>();
    std::uint32_t src_index = isrc + get_dest_buffer_base();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(src_index);
    // Dst face 0, rows 0..7 -> SrcB face 0, rows 0..7: two four-row MOVD2B
    hal_lib::move<move::Span<move::Dst, move::SrcB> {
        .from_row = move::face(0).row(0), .to_row = move::face(0).row(0), .rows = move::rows::Eight, .address_modifier = hal::AddressModifier::AddrMod1}>();
    if constexpr (clear_dest)
    {
        hal_lib::sdpa_clear_dest<DST, IS_FP32_MATH_DEST_EN>();
    }
}

template <
    EltwiseBinaryType eltwise_binary_type,
    std::uint32_t num_tiles,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    bool clear_dest      = false,
    bool skip_signalling = false,
    std::uint32_t output_granularity>
inline void _llk_math_sdpa_bcast_col_srca_srcb_reuse_(std::uint32_t dst_index)
{
    namespace cfg = hal::cfg;
    namespace rwc = hal::counters::rwc;

    static_assert(output_granularity >= 1, "output_granularity must be >= 1");
    static_assert(num_tiles % output_granularity == 0, "num_tiles must be divisible by output_granularity");

    cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(dst_index + get_dest_buffer_base());
    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0)}>();

    // output_granularity tiles are computed per FPU->SFPU signal. output_granularity == 1
    // recovers the per-tile signalling cadence.
    for (std::uint32_t tile_num = 0; tile_num < num_tiles; tile_num += output_granularity)
    {
        for (std::uint32_t g = 0; g < output_granularity; g++)
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }
        if constexpr (!skip_signalling)
        {
            hal_lib::sdpa_post_fpu_sfpu();
        }
    }
    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}>();
}

template <EltwiseBinaryType eltwise_binary_type, MathFidelity math_fidelity, std::uint32_t FIDELITY_INCREMENT>
inline void sdpa_bcast_col_srca_srcb_reuse_configure_addrmod([[maybe_unused]] const std::uint32_t num_faces)
{
    namespace addr_mod           = hal_lib::addr_mod;
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    // Use srcA for data movement
    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL))
    {
        constexpr addr_mod::Math hold {};
        addr_mod::set<hal::AddressModifier::AddrMod1, hold>();

        if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL && high_fidelity)
        {
            constexpr addr_mod::Math rewind_dest_next_fidelity {.dest = {.cr = 1}, .fidelity = {.incr = FIDELITY_INCREMENT}};
            addr_mod::set<hal::AddressModifier::AddrMod0, rewind_dest_next_fidelity>();
            constexpr addr_mod::Math next_dest_rows_reset_fidelity {.dest = {.incr = 8, .c2cr = 1}, .fidelity = {.clr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod2, next_dest_rows_reset_fidelity>();
            addr_mod::set<hal::AddressModifier::AddrMod3, next_dest_rows_reset_fidelity>();
        }
        else
        {
            constexpr addr_mod::Math step_dest_rows {.dest = {.incr = 8}};
            addr_mod::set<hal::AddressModifier::AddrMod0, step_dest_rows>();
            addr_mod::set<hal::AddressModifier::AddrMod2, step_dest_rows>();
        }
    }
}

template <EltwiseBinaryType eltwise_binary_type, std::uint32_t num_tiles, MathFidelity math_fidelity, bool skip_addrmod = false>
inline void _llk_math_sdpa_bcast_col_srca_srcb_reuse_init_(const std::uint32_t num_faces, const std::uint32_t acc_to_dest)
{
    namespace cfg = hal::cfg;
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    constexpr std::uint32_t math_fidelity_increment = 1;

    if constexpr (!skip_addrmod)
    {
        sdpa_bcast_col_srca_srcb_reuse_configure_addrmod<eltwise_binary_type, math_fidelity, math_fidelity_increment>(num_faces);
    }

    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL))
    {
        sdpa_bcast_col_srca_srcb_reuse_configure_mop<eltwise_binary_type, num_tiles, math_fidelity>(num_faces, acc_to_dest);
    }

    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());

    // math::reset_counters(p_setrwc::SET_ABD_F)
    hal_lib::reset_counters_abd_f();
}
